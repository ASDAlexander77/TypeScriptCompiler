#include "programbuild.h"

#include "heldmessages.h"
#include "importscan.h"
#include "threadcount.h"

#include "TypeScript/TypeScriptCompiler/Defines.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>

namespace cl = llvm::cl;

extern cl::opt<std::string> inputFilename;
extern cl::opt<enum Action> emitAction;
extern cl::opt<unsigned> jobs;
extern cl::list<std::string> objs;

int buildExe(int, char **, std::string, CompileOptions &, const std::vector<std::string> &);

static unsigned jobCount()
{
    return threadCount(jobs);
}

// Options of LLVM and MLIR that need one module at a time: they print while a module is compiled, whatever its messages'
// stream, or count over all of them, or name one file that every module writes. So does TSLANG_GPU_DUMP (gpu.cpp): its
// files are named by the GPU only
static bool needsOneAtATime()
{
    if (auto dumpTo = llvm::sys::Process::GetEnv("TSLANG_GPU_DUMP"); dumpTo && !dumpTo->empty())
    {
        return true;
    }

    static constexpr llvm::StringLiteral prefixes[] = {
        "debug",         "filter-print", "info-output", "mlir-debug",         "mlir-pass-", "mlir-print-ir",
        "mlir-timing",   "opt-bisect",   "print-",      "split-dwarf-output", "stats",      "time-",
    };
    return llvm::any_of(cl::getRegisteredOptions(), [](auto &option) {
        return option.second->getNumOccurrences() > 0 &&
               llvm::any_of(prefixes, [&](llvm::StringRef prefix) { return option.first.starts_with(prefix); });
    });
}

bool buildsInParallel(const CompileOptions &compileOptions)
{
    // -mm=own finishes a module with the facts of those it imports; an object given stands for a module, or reads its
    // classes; stdin is read once, and has no folder to scan from
    return emitAction == Action::BuildExe && compileOptions.memoryModel != MemoryModelOwn && objs.empty() &&
           inputFilename != "-" && jobCount() > 1 && !needsOneAtATime();
}

// A module while a thread compiles it: what it said, none of it printed yet, and its place in the order of the messages,
// if that is known
struct CompiledModule
{
    HeldMessages &messages;
    const std::optional<size_t> &place;
};

// this thread's
static thread_local const CompiledModule *compiledHere = nullptr;

// 0, or the error of `work`, which compiles `module`; what it throws is an error too, kept in `thrown` (a build without
// exceptions has none to catch)
static int runGuarded(const CompiledModule &module, llvm::function_ref<int()> work, std::exception_ptr &thrown)
{
    llvm::SaveAndRestore<const CompiledModule *> here(compiledHere, &module);
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try
    {
        return work();
    }
    catch (...)
    {
        thrown = std::current_exception();
        return -1;
    }
#else
    return work();
#endif
}

namespace
{

// One build, in the stages of compileOneAfterAnother: every module is generated, the steps that look at the whole
// program run, every module is finished (passes, LLVM, object), and the objects are linked. The modules of one stage
// run on the pool, each in a context of its own and on one thread; all else runs on the thread that calls run().
class ProgramBuild
{
  public:
    ProgramBuild(int argc, char **argv, const CompileOptions &compileOptions)
        : argc(argc), argv(argv), baseOptions(compileOptions), pool(llvm::hardware_concurrency(jobCount()))
    {
        baseOptions.sharesParses = true;
        fatalErrors.emplace(
            [](void *build, const char *reason, bool isCrash) {
                static_cast<ProgramBuild *>(build)->endByFatalError(reason, isCrash);
            },
            this);
    }

    ~ProgramBuild()
    {
        // (a module nobody waited for may still be on the pool)
        pool.wait();
        if (!keepsObjects)
        {
            removeObjects();
        }
    }

    // 0 or the error, its messages printed. With importCycle set nothing is printed nor built, and what `thrown` holds
    // is the caller's to throw again.
    int run();

    bool importCycle = false;
    std::exception_ptr thrown;

  private:
    // A module put on the pool to be generated, perhaps before it is known whether the program has it
    struct StartedModule
    {
        std::unique_ptr<GeneratedImport> entry = std::make_unique<GeneratedImport>();
        // what its generation says, until its place is known
        HeldMessages messages;
        // among the program's modules, its own the first; none: not one of them, or not known yet
        std::optional<size_t> place;
        bool done = false;
        int error = 0;
        std::exception_ptr thrown;
    };

    int generateModules();
    StartedModule &start(const std::string &path, bool isProgram);
    bool isWanted(const StartedModule &module) const;
    void setOrder(StartedModule &programModule);
    void sayInOrder(StartedModule &module);
    int waitForGenerated();

    int generateAgain(llvm::ArrayRef<size_t> places, llvm::ArrayRef<std::vector<std::string>> classesReadByName);
    int finishModules();
    int link();

    int runOnPool(llvm::ArrayRef<size_t> startOrder, llvm::function_ref<int(size_t, llvm::raw_ostream &)> work);
    void removeObjects();
    void endByFatalError(const char *reason, bool isCrash);

    int argc;
    char **argv;
    // what every module is compiled with; each has its own copy, with its own messages
    CompileOptions baseOptions;

    // the program's own module, and those it imports in today's order: each after those it imports
    std::unique_ptr<GeneratedImport> program;
    std::vector<std::unique_ptr<GeneratedImport>> imports;
    // by place: the imports, then the program
    std::vector<FinishedModule> finished;
    bool keepsObjects = false;

    // Guards what follows and `finished`, and is held while messages are printed. Recursive, and the only lock, for
    // endByFatalError
    std::recursive_mutex mutex;
    std::condition_variable_any generated;
    // by canonical path
    std::map<std::string, StartedModule> started;
    // of them the program's, in order, itself the first: known once it is generated
    std::vector<StartedModule *> modules;
    // the messages of the stage that runs, by place in it; the first stage's from when `modules` is known
    std::optional<OrderedMessages> order;

    // while modules are on the pool
    std::optional<llvm::ScopedFatalErrorHandler> fatalErrors;

    // the last: its threads use all of the above
    llvm::StdThreadPool pool;
};

int ProgramBuild::run()
{
    if (auto error = generateModules(); error || importCycle)
    {
        return error;
    }

    auto again = [&](llvm::ArrayRef<size_t> places, llvm::ArrayRef<std::vector<std::string>> classesReadByName) {
        return generateAgain(places, classesReadByName);
    };
    if (auto error = runProgramSteps(program->module, program->options, imports, again))
    {
        return error;
    }

    if (auto error = finishModules())
    {
        return error;
    }

    return link();
}

// The program is generated first, and says at its end which modules it has and in what order (sourceImports). So that
// they need not wait for it, the import statements are read meanwhile (scanImports), and what they name is started. The
// scan may name a file the program turns out not to have, which is dropped with what it said, or miss one.
int ProgramBuild::generateModules()
{
    start(canonicalPath(inputFilename), /*isProgram=*/true);

    // (what it says of a file, the file's generation says again)
    auto scanOptions = baseOptions;
    scanOptions.messages = &llvm::nulls();
    auto files = scanImports(inputFilename, scanOptions, pool).files;
    for (auto &file : files)
    {
        start(file, /*isProgram=*/false);
    }

    // (one after another says no such line: test-exe-jobs-errors)
    if (auto asked = std::getenv("TSLANG_MLIRGEN_STATS"); asked && *asked && *asked != '0')
    {
        // (in one piece: other threads write there)
        llvm::errs() << "mlirgen-stats: importsScanned=" + std::to_string(files.size()) + "\n";
    }

    {
        std::unique_lock<std::recursive_mutex> lock(mutex);
        generated.wait(lock, [&] { return order.has_value(); });
    }

    if (importCycle)
    {
        return 0;
    }

    if (auto error = waitForGenerated())
    {
        return error;
    }

    program = std::move(modules.front()->entry);
    for (auto *module : llvm::drop_begin(modules))
    {
        imports.push_back(std::move(module->entry));
    }

    findSharedLibraries(*program->module, program->options);
    return 0;
}

// The module of the file, put on the pool unless it is there already
ProgramBuild::StartedModule &ProgramBuild::start(const std::string &path, bool isProgram)
{
    std::lock_guard<std::recursive_mutex> lock(mutex);
    auto [found, isNew] = started.try_emplace(path);
    auto &module = found->second;
    if (!isNew)
    {
        return module;
    }

    // (a program that imports nothing keeps its context's threads: it is compiled alone)
    module.entry->contextThreads = isProgram;
    module.entry->import = isProgram ? inputFilename.getValue() : path;
    pool.async([this, &module, isProgram] {
        {
            std::lock_guard<std::recursive_mutex> lock(mutex);
            if (!isWanted(module))
            {
                return;
            }
        }

        auto options = baseOptions;
        options.messages = &module.messages;
        std::exception_ptr thrown;
        auto error = runGuarded(
            {module.messages, module.place},
            [&] {
                return isProgram ? generateModule(*module.entry, options) : generateImportedModule(*module.entry, options);
            },
            thrown);

        std::lock_guard<std::recursive_mutex> lock(mutex);
        module.done = true;
        module.error = error;
        module.thrown = thrown;
        if (isProgram)
        {
            setOrder(module);
        }
        else
        {
            sayInOrder(module);
        }

        generated.notify_all();
    });
    return module;
}

// Not a module the program does not have, nor one after a module that failed. Under the lock.
bool ProgramBuild::isWanted(const StartedModule &module) const
{
    return !order || (module.place && order->wanted(*module.place));
}

// The program is generated, and with it its modules and their order are known: those the scan missed are started, and any
// other is not wanted from now on. If it failed, it is the only one; with an import cycle there is none. Under the lock.
void ProgramBuild::setOrder(StartedModule &programModule)
{
    auto &programOptions = programModule.entry->options;
    importCycle = !programModule.error && programOptions.importCycle;
    if (!importCycle)
    {
        modules.push_back(&programModule);
        if (!programModule.error)
        {
            for (auto &import : programOptions.sourceImports)
            {
                modules.push_back(&start(import, /*isProgram=*/false));
            }
        }
    }

    order.emplace(modules.size(), mutex);
    for (auto [place, module] : llvm::enumerate(modules))
    {
        module->place = place;
    }

    for (auto *module : modules)
    {
        if (module->done)
        {
            sayInOrder(*module);
        }
    }
}

// What a module's generation said, once it is done and its place is known, whichever comes last. Under the lock.
void ProgramBuild::sayInOrder(StartedModule &module)
{
    if (order && module.place)
    {
        module.messages.printTo(order->stream(*module.place));
        order->finished(*module.place, module.error);
    }
}

// 0 or the error of the first module, in order, that failed
int ProgramBuild::waitForGenerated()
{
    std::unique_lock<std::recursive_mutex> lock(mutex);
    generated.wait(lock, [&] {
        return llvm::all_of(modules, [&](auto *module) { return module->done || !isWanted(*module); });
    });

    for (auto *module : modules)
    {
        if (module->error)
        {
            thrown = module->thrown;
            return module->error;
        }
    }

    return 0;
}

// One round of generateReadElsewhere: its modules do not depend on each other
int ProgramBuild::generateAgain(llvm::ArrayRef<size_t> places, llvm::ArrayRef<std::vector<std::string>> classesReadByName)
{
    std::vector<size_t> startOrder(places.size());
    std::iota(startOrder.begin(), startOrder.end(), 0);
    return runOnPool(startOrder, [&](size_t index, llvm::raw_ostream &messages) {
        auto place = places[index];
        auto &classes = classesReadByName[place];
        auto options = baseOptions;
        options.messages = &messages;
        if (place > 0)
        {
            return generateImportedModule(*imports[place - 1], options, classes);
        }

        program->contextThreads = false;
        auto error = generateModule(*program, options, classes);
        if (!error)
        {
            findSharedLibraries(*program->module, program->options);
        }

        return error;
    });
}

int ProgramBuild::finishModules()
{
    auto programPlace = imports.size();
    {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        finished.resize(programPlace + 1);
    }

    // (a copy: the program's options are used by the thread that finishes it)
    auto sourceImports = program->options.sourceImports;
    auto finish = [&](size_t place, llvm::raw_ostream *messages) {
        auto &entry = place == programPlace ? *program : *imports[place];
        entry.options.messages = messages;
        FinishedModule module;
        auto error = place == programPlace ? finishProgramModule(argc, argv, entry, programPlace, module)
                                           : finishImportedModule(argc, argv, entry, sourceImports, module);
        entry.options.messages = nullptr;
        std::lock_guard<std::recursive_mutex> lock(mutex);
        finished[place] = std::move(module);
        return error;
    };
    if (imports.empty())
    {
        // the program alone: here, with its context's threads
        return finish(programPlace, nullptr);
    }

    program->context->disableMultithreading();

    // the biggest source first: the longest to compile, started last it was the last to end
    std::vector<uint64_t> sizes(finished.size());
    for (auto [place, import] : llvm::enumerate(imports))
    {
        llvm::sys::fs::file_size(import->import, sizes[place]);
    }

    llvm::sys::fs::file_size(program->import, sizes[programPlace]);
    std::vector<size_t> startOrder(finished.size());
    std::iota(startOrder.begin(), startOrder.end(), 0);
    llvm::stable_sort(startOrder, [&](size_t a, size_t b) { return sizes[a] > sizes[b]; });
    return runOnPool(startOrder, [&](size_t place, llvm::raw_ostream &messages) { return finish(place, &messages); });
}

int ProgramBuild::link()
{
    // the driver that links shuts LLVM down (llvm::InitLLVM, exe.cpp): no module may still be on the pool, not even
    // one that is not the program's
    pool.wait();
    fatalErrors.reset();
    // (those the program does not have still hold theirs)
    started.clear();

    std::vector<std::string> objects;
    for (auto &module : llvm::drop_end(finished))
    {
        objects.push_back(module.object);
        program->options.libraryDeclarations += module.declarations;
    }

    auto error = buildExe(argc, argv, finished.back().object, program->options, objects);
    keepsObjects = !error && programNeedsObjects(program->options);
    return error;
}

// Runs `work` on the pool for each index of `startOrder`, which has every one from 0 once, and waits. What the work says
// is printed in the order of the indexes. 0, or the error of the first index that failed; one after it may not be
// started.
int ProgramBuild::runOnPool(llvm::ArrayRef<size_t> startOrder, llvm::function_ref<int(size_t, llvm::raw_ostream &)> work)
{
    struct Result
    {
        int error = 0;
        std::exception_ptr thrown;
    };

    {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        order.emplace(startOrder.size(), mutex);
    }

    std::vector<Result> results(startOrder.size());
    {
        // (its end waits)
        llvm::ThreadPoolTaskGroup group(pool);
        for (auto index : startOrder)
        {
            group.async([&, index] {
                if (!order->wanted(index))
                {
                    return;
                }

                auto &result = results[index];
                auto &messages = order->stream(index);
                std::optional<size_t> place = index;
                result.error = runGuarded({messages, place}, [&] { return work(index, messages); }, result.thrown);
                order->finished(index, result.error);
            });
        }
    }

    for (auto &result : results)
    {
        if (result.error)
        {
            thrown = result.thrown;
            return result.error;
        }
    }

    return 0;
}

void ProgramBuild::removeObjects()
{
    for (auto &module : finished)
    {
        removeModuleObject(module.object);
    }
}

// An error LLVM ends the process for, on any thread that compiles. The modules before this thread's, in order, come first
// as they do one after another: what they said is printed, and if one of them has failed, its error is the build's. Only
// as far as they are finished: those still compiled, or not started, are not waited for, as every thread may be in here,
// so an error one of them would have had is not seen. While the program itself is still generated, no other module's error
// is: their order is not known yet. Nor is it known of a module only the scan found that the program would not have it, or
// have ended before it.
//
// The lock is not given back: nothing is printed after this, and a thread that fails meanwhile waits for the end. There
// is no other lock to wait for with it, and this thread may hold it already.
void ProgramBuild::endByFatalError(const char *reason, bool isCrash)
{
    mutex.lock();
    // (a module that has no place comes after all that have)
    auto place = compiledHere ? compiledHere->place : std::nullopt;
    auto error = order ? order->endAt(place.value_or(SIZE_MAX)) : 0;
    removeObjects();
    if (!error)
    {
        if (compiledHere)
        {
            compiledHere->messages.printTo(llvm::errs());
        }

        llvm::errs() << "LLVM ERROR: " << reason << '\n';
        if (isCrash)
        {
            // LLVM ends it, with the stack
            return;
        }

        error = 1;
    }

    // as LLVM does once this returns, but for the destructors of static objects: other threads still use them
    llvm::sys::RunInterruptHandlers();
    std::_Exit(error);
}

} // namespace

int buildProgram(int argc, char **argv, const CompileOptions &compileOptions)
{
    std::exception_ptr thrown;
    {
        ProgramBuild build(argc, argv, compileOptions);
        auto error = build.run();
        thrown = build.thrown;
        if (!thrown && !build.importCycle)
        {
            return error;
        }
    }

    // on this thread, where nothing catches it either: the compiler ends as it does for one module after another
    if (thrown)
    {
        std::rethrow_exception(thrown);
    }

    return compileOneAfterAnother(argc, argv, compileOptions);
}
