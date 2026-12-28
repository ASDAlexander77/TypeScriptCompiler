// The JIT cache: every .ts file a JIT run needs - the program and each .ts module it imports - is
// compiled into an object of its own and kept in a cache folder, `__jit` beside the source (or
// the folder given with --jit-cache-dir). The next run loads the object instead of compiling the
// file again, as long as nothing it was compiled from has changed.
//
// Next to each object is a manifest (<object>.deps) saying what the object was compiled from:
//
//   tslang-jit-cache 1
//   compiler <the tslang executable's size and time>
//   object <hash of the object>
//   init <the function the file's global constructors were moved into>
//   gctors <1 if the file has __mlir_gctors>
//   import <a .ts module the file itself imports, whose object has to be loaded beside it>
//   dep <hash> <a file it was compiled from: itself, what it references, lib.d.ts>
//   iface <hash> <a .ts module it imports, directly or through another: what it was compiled against>
//   absent <a path an import was looked for at and nothing was there>
//
// An object is used only if every one of these still holds. The name of an object is the file's
// name and a hash of its path and the options it was compiled with, so a run with other options
// has objects of its own and does not replace these.

#include "TypeScript/DataStructs.h"
#include "TypeScript/Defines.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Support/Timing.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/xxhash.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"

#include "TypeScript/LibraryDeclarations.h"
#include "TypeScript/MLIRGen.h"
#include "TypeScript/ProgramClassFacts.h"

#include "jitcache.h"

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

#define DEBUG_TYPE "tslang"

namespace cl = llvm::cl;

extern cl::opt<bool> enableOpt;
extern cl::opt<int> optLevel;
extern cl::opt<int> sizeLevel;
extern cl::opt<std::string> mainFuncName;
extern cl::opt<bool> verifyOwnership;
extern cl::opt<bool> ownSkipInference;
extern cl::opt<bool> noStackPromotion;
extern cl::opt<bool> noStringAppendBuilder;
extern cl::opt<unsigned> stackPromotionMaxObject;
extern cl::opt<unsigned> stackPromotionMaxFrame;
extern cl::opt<bool> ownReport;
extern cl::opt<std::string> jitCacheDir;
extern cl::opt<unsigned> jitJobs;

std::unique_ptr<mlir::MLIRContext> createMLIRContext();
int compileTypeScriptFileIntoMLIR(mlir::MLIRContext &, llvm::StringRef, llvm::SourceMgr &, mlir::OwningOpRef<mlir::ModuleOp> &, CompileOptions &);
int runMLIRPasses(mlir::MLIRContext &, llvm::SourceMgr &, mlir::OwningOpRef<mlir::ModuleOp> &, CompileOptions &);
bool closeJitProgram(mlir::ModuleOp module, CompileOptions &compileOptions);
extern llvm::cl::list<std::string> ownFacts;
extern llvm::cl::list<std::string> clSharedLibs;
mlir::TimingScope &compileTiming();
int registerMLIRDialects(mlir::ModuleOp);
std::string takeLibraryDeclarations(llvm::Module &, llvm::StringRef);
std::function<llvm::Error(llvm::Module *)> getTransformer(bool, int, int, CompileOptions &, llvm::TargetMachine *);
llvm::Error addEntryThunk(llvm::Module &, llvm::StringRef);
void addJitImageStart(llvm::Module &);

#define JIT_CACHE_FORMAT "tslang-jit-cache 5"
#define JIT_CACHE_DIR "__jit"
#define JIT_INIT_PREFIX "__tslang_jit_init_"

namespace
{

// What a cached object exports, beside it: <file>.ts.<hash>.d.ts for <file>.ts.<hash>.obj (or .o), declarations
// a reader opens as any .d.ts.
std::string declarationsPath(llvm::StringRef objectPath)
{
    llvm::SmallString<256> path(objectPath);
    llvm::sys::path::replace_extension(path, ".d.ts");
    return path.str().str();
}

std::string hashString(llvm::StringRef data)
{
    return llvm::utohexstr(llvm::xxh3_64bits(data), /*LowerCase=*/true, /*Width=*/16);
}

std::string canonicalPath(llvm::StringRef path)
{
    llvm::SmallString<256> canonical;
    if (!llvm::sys::fs::real_path(path, canonical))
    {
        return canonical.str().str();
    }

    canonical = path;
    llvm::sys::fs::make_absolute(canonical);
    llvm::sys::path::remove_dots(canonical, /*remove_dot_dot=*/true);
    return canonical.str().str();
}

// Written beside the final name and renamed over it, so a run reading the cache - another test
// running the same module at the same time, say - never sees half a file.
bool writeFileAtomically(llvm::StringRef path, llvm::StringRef content)
{
    int fd;
    llvm::SmallString<256> tempPath;
    if (llvm::sys::fs::createUniqueFile(path + ".%%%%%%%%.tmp", fd, tempPath))
    {
        return false;
    }

    {
        llvm::raw_fd_ostream os(fd, /*shouldClose=*/true);
        os << content;
        os.close();
        if (os.has_error())
        {
            os.clear_error();
            llvm::sys::fs::remove(tempPath);
            return false;
        }
    }

    if (llvm::sys::fs::rename(tempPath, path))
    {
        llvm::sys::fs::remove(tempPath);
        return false;
    }

    return true;
}

// The JIT runs no object's llvm.global_ctors - only an IR module's, whose constructors its
// platform takes out before compiling it. So they are taken out here, into one function, in the
// order of their priority; the JIT calls it before the program starts (runJitProgram).
std::string moveGlobalCtorsIntoFunction(llvm::Module &llvmModule, llvm::StringRef functionName)
{
    auto *globalCtors = llvmModule.getNamedGlobal("llvm.global_ctors");
    if (!globalCtors)
    {
        return "";
    }

    struct Ctor
    {
        unsigned priority;
        llvm::Function *function;
    };

    std::vector<Ctor> ctors;
    for (auto ctor : llvm::orc::getConstructors(llvmModule))
    {
        if (ctor.Func)
        {
            ctors.push_back({ctor.Priority, ctor.Func});
        }
    }

    globalCtors->eraseFromParent();
    if (ctors.empty())
    {
        return "";
    }

    std::stable_sort(ctors.begin(), ctors.end(), [](const Ctor &a, const Ctor &b) { return a.priority < b.priority; });

    auto &context = llvmModule.getContext();
    auto *initFunction = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getVoidTy(context), false),
                                                llvm::Function::ExternalLinkage, functionName, llvmModule);
    // a constructor may throw through it; Win64 can only unwind a frame it has unwind info for
    initFunction->setUWTableKind(llvm::UWTableKind::Async);

    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", initFunction));
    for (auto &ctor : ctors)
    {
        auto *call = builder.CreateCall(ctor.function->getFunctionType(), ctor.function);
        call->setCallingConv(ctor.function->getCallingConv());
    }

    builder.CreateRetVoid();
    return functionName.str();
}

// A definition several objects have - a class's `.size`, say, in the module declaring the class
// and in every module importing it - is put in a COMDAT, and a linker keeps one of them. RTDyld
// does that for COFF (ORC takes a COMDAT symbol for a weak one) but not for ELF, where the second
// object loaded fails with "duplicate definition". Made weak, ORC keeps the first.
// The functions and globals of a module in the order of their names, for its object: an import declared from its
// source and one declared from its object's declarations (its .d.ts) lead MLIR generation to make the same functions in
// another order (a library helper made first by one route, later by the other), and the objects were not the same.
// Unnamed ones keep their order, after the named; the image's start stays first.
void sortModuleSymbols(llvm::Module &llvmModule)
{
    // A generic's instance (`Map<si32,si32>`) is defined by every module that makes it; its functions are linkonce, and
    // go when nothing uses them, but its size (`Map<si32,si32>..size`) stayed: made by a module declared from its source
    // (a field's type), not by one declared from its declarations when nothing reaches it. Dropped when unused: a module
    // using it has its own.
    std::vector<llvm::GlobalVariable *> unusedInstanceSizes;
    for (auto &global : llvmModule.globals())
    {
        auto name = global.getName();
        if (!global.isDeclaration() && global.use_empty() && global.hasComdat() && name.contains('<') &&
            name.ends_with("..size"))
        {
            unusedInstanceSizes.push_back(&global);
        }
    }

    for (auto *global : unusedInstanceSizes)
    {
        global->eraseFromParent();
    }

    auto byName = [](auto *a, auto *b) {
        if (a->hasName() != b->hasName())
        {
            return a->hasName();
        }

        return a->getName() < b->getName();
    };

    std::vector<llvm::Function *> functions;
    for (auto &function : llvmModule)
    {
        functions.push_back(&function);
    }

    std::stable_sort(functions.begin(), functions.end(), byName);
    for (auto *function : functions)
    {
        llvmModule.getFunctionList().remove(function);
        llvmModule.getFunctionList().push_back(function);
    }

    // still first: the start of the image, below every function's unwind data (addJitImageStart)
    if (auto *imageStart = llvmModule.getFunction("__tslang_jit_image_start"))
    {
        llvmModule.getFunctionList().remove(imageStart);
        llvmModule.getFunctionList().push_front(imageStart);
    }

    std::vector<llvm::GlobalVariable *> globals;
    for (auto &global : llvmModule.globals())
    {
        globals.push_back(&global);
    }

    std::stable_sort(globals.begin(), globals.end(), byName);
    for (auto *global : globals)
    {
        llvmModule.removeGlobalVariable(global);
        llvmModule.insertGlobalVariable(global);
    }
}

// Before the optimizer: what nothing in the object reaches (a generic's instance only a declaration names, and the
// helpers of `any` it asked for). How much of it there is depends on whether an import was declared from its source or
// from its object's declarations, and the optimizer is not blind to it: a call through a pointer was tested against a
// function only such code named, which kept the function in the object (#2626).
void removeUnusedDefinitions(llvm::Module &llvmModule)
{
    llvm::ModuleAnalysisManager analyses;
    llvm::GlobalDCEPass().run(llvmModule, analyses);
}

void weakenComdatDefinitions(llvm::Module &llvmModule)
{
    if (!llvmModule.getTargetTriple().isOSBinFormatELF())
    {
        return;
    }

    for (auto &globalObject : llvmModule.global_objects())
    {
        if (globalObject.hasComdat() && !globalObject.isDeclaration() && globalObject.hasExternalLinkage())
        {
            globalObject.setLinkage(llvm::GlobalValue::WeakAnyLinkage);
        }
    }
}

struct Manifest
{
    std::string compiler;
    std::string objectHash;
    std::string initFunction;
    bool hasGCtorsMethod = false;
    // the hash of the declarations its object exports: what a module importing it is compiled against
    std::string declarationsHash;
    // what a module importing it depends on: the hash of those declarations, and of its own sources too when they do not
    // say all it exports (--export=none, --embed-declarations=false: importers read the source, #2630)
    std::string exportsHash;
    // the modules its own files import, in their order: loaded before it. What those import is theirs to say (#2629)
    std::vector<std::string> imports;
    // hash, path
    std::vector<std::pair<std::string, std::string>> deps;
    // where an import was looked for and nothing was: a file there now may be what the import names (#2631)
    std::vector<std::string> absent;
    // The modules it imports, directly or through another: the hash of their declarations (exportsHash)
    // when it was compiled, by canonical path. Their sources are not its deps: a change that leaves what a
    // module declares as it was - a body, an initializer, a default value - leaves the code of a module
    // importing it as it was too, and only the module itself is compiled again.
    std::vector<std::pair<std::string, std::string>> interfaces;
    // the shared libraries it imports, and whether at run time: a module declared from its declarations
    // (declarationsPath) imports them first
    std::vector<std::pair<std::string, bool>> libraries;
    // the classes it reads by name and those it defines, with their bases: what decides whether another module of a
    // program is compiled with its classes read so (#2624)
    mlir::typescript::ModuleClassReads classReads;

    // the modules it imports, directly or through another, each after those it imports
    std::vector<std::string> reachedImports() const
    {
        std::vector<std::string> reached;
        for (auto &interface : interfaces)
        {
            reached.push_back(interface.second);
        }

        return reached;
    }

    std::string str() const
    {
        std::string text;
        llvm::raw_string_ostream os(text);
        os << JIT_CACHE_FORMAT "\n";
        os << "compiler " << compiler << "\n";
        os << "object " << objectHash << "\n";
        os << "init " << (initFunction.empty() ? "-" : initFunction) << "\n";
        os << "gctors " << (hasGCtorsMethod ? 1 : 0) << "\n";
        os << "decls " << declarationsHash << "\n";
        os << "exports " << exportsHash << "\n";
        for (auto &import : imports)
        {
            os << "import " << import << "\n";
        }

        for (auto &[hash, path] : deps)
        {
            os << "dep " << hash << " " << path << "\n";
        }

        for (auto &path : absent)
        {
            os << "absent " << path << "\n";
        }

        for (auto &[hash, path] : interfaces)
        {
            os << "iface " << hash << " " << path << "\n";
        }

        for (auto &[path, dynamic] : libraries)
        {
            os << "lib " << (dynamic ? 1 : 0) << " " << path << "\n";
        }

        for (auto &name : classReads.readByName)
        {
            os << "reads " << name << "\n";
        }

        for (auto &[name, bases] : classReads.classBases)
        {
            os << "class " << name << "\n";
            for (auto &base : bases)
            {
                os << "base " << base << "\n";
            }
        }

        return text;
    }

    bool parse(llvm::StringRef text)
    {
        llvm::SmallVector<llvm::StringRef> lines;
        text.split(lines, '\n', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
        if (lines.empty() || lines.front().rtrim() != JIT_CACHE_FORMAT)
        {
            return false;
        }

        for (auto line : llvm::ArrayRef(lines).drop_front())
        {
            line = line.rtrim("\r");
            auto [key, value] = line.split(' ');
            if (key == "compiler")
            {
                compiler = value.str();
            }
            else if (key == "object")
            {
                objectHash = value.str();
            }
            else if (key == "init")
            {
                initFunction = value == "-" ? "" : value.str();
            }
            else if (key == "gctors")
            {
                hasGCtorsMethod = value == "1";
            }
            else if (key == "decls")
            {
                declarationsHash = value.str();
            }
            else if (key == "exports")
            {
                exportsHash = value.str();
            }
            else if (key == "absent")
            {
                absent.push_back(value.str());
            }
            else if (key == "import")
            {
                imports.push_back(value.str());
            }
            else if (key == "dep")
            {
                auto [hash, path] = value.split(' ');
                deps.push_back({hash.str(), path.str()});
            }
            else if (key == "lib")
            {
                auto [dynamic, path] = value.split(' ');
                libraries.push_back({path.str(), dynamic == "1"});
            }
            else if (key == "reads")
            {
                classReads.readByName.push_back(value.str());
            }
            else if (key == "class")
            {
                classReads.classBases.emplace_back(value.str(), std::vector<std::string>());
            }
            else if (key == "base" && !classReads.classBases.empty())
            {
                classReads.classBases.back().second.push_back(value.str());
            }
            else if (key == "iface")
            {
                auto [hash, path] = value.split(' ');
                interfaces.push_back({hash.str(), path.str()});
            }
            else
            {
                return false;
            }
        }

        return !compiler.empty() && !objectHash.empty() && !declarationsHash.empty() && !exportsHash.empty();
    }
};

class JitUnitBuilder
{
  public:
    JitUnitBuilder(const char *argv0, const CompileOptions &compileOptions, llvm::orc::JITTargetMachineBuilder &tmBuilder,
                   std::vector<JitUnit> &units)
        : compileOptions(compileOptions), tmBuilder(tmBuilder), units(units), compilerId(jitCompilerId(argv0))
    {
    }

    // Every file the program needs, each loaded from the cache or compiled. The files are
    // independent of one another - each is compiled from its sources alone, what it imports only
    // declared - so they are compiled at the same time (--jit-jobs), each in a context of its own:
    // a file's imports are known once it is done (its manifest; the program's lists every module
    // it reaches), and each of them is put on the pool as it is found. Then the units are put in
    // the order the loader needs, by the walk a sequential build made: what a file imports before
    // the file, the program last.
    int build(llvm::StringRef mainFile)
    {
        mainPath = canonicalPath(mainFile);
        unsigned jobs = jitJobs ? jitJobs.getValue() : llvm::hardware_concurrency().compute_thread_count();
        if (jobs < 1)
        {
            jobs = 1;
        }

        {
            llvm::StdThreadPool pool(llvm::hardware_concurrency(jobs));
            this->pool = &pool;
            // The program's file, then what it imports: known from its manifest once it is done. Not in the cache,
            // it is compiled first and the others wait; so the files' imports are read from their texts instead
            // (scanImports), and every file starts now. An import cycle is the program's compile to find: then they
            // wait as before.
            auto files = manifestCurrent(mainPath, /*isMain=*/true) ? std::vector<std::string>() : scanImports(pool);
            cachedModules = cachedDeclarations();
            schedule(mainPath, /*isMain=*/true, /*useCache=*/true);
            for (auto &file : files)
            {
                schedule(file, /*isMain=*/false, /*useCache=*/true);
            }

            pool.wait();

            // A file loaded from the cache was compiled against the declarations of the modules it imports:
            // one whose declarations are not those any more - compiled again, or compiled again now - is
            // compiled again too. Its own declarations may change with it, so again until none is left.
            auto compileStale = [&] {
                while (!failed)
                {
                    std::vector<std::pair<std::string, bool>> stale;
                    for (auto &[path, node] : nodes)
                    {
                        if (!node.compiled && !interfacesCurrent(node))
                        {
                            stale.push_back({path, node.unit.isMain});
                        }
                    }

                    if (stale.empty())
                    {
                        break;
                    }

                    for (auto &[path, isMain] : stale)
                    {
                        LLVM_DEBUG(llvm::dbgs() << "JIT cache: " << path << " is out of date: what it imports declares other things\n";);
                        schedule(path, isMain, /*useCache=*/false);
                    }

                    pool.wait();
                }
            };
            compileStale();

            // The deferred files, compiled again: each module done now declared from what its object exports - its own
            // facts with it (TSLANG 259). Their errors, if any, are the ones said this time.
            // One that imports another waits for it (#2627): compiled again beside it, it was generated from its source
            // once more, without its facts, and that time its errors were said.
            while (!failed && !deferred.empty())
            {
                auto declarations = cachedModules;
                for (auto &[path, node] : nodes)
                {
                    if (!node.declarations.empty())
                    {
                        declarations[path] = {node.declarations, node.manifest.reachedImports(), node.manifest.libraries};
                    }
                }

                std::vector<Deferred> retry, waiting;
                for (auto &file : deferred)
                {
                    auto waits = llvm::any_of(deferred, [&](auto &other) {
                        return other.path != file.path && llvm::is_contained(file.reached, other.path);
                    });
                    (waits ? waiting : retry).push_back(file);
                }

                // (each waits for another, an import cycle: all of them now)
                if (retry.empty())
                {
                    retry.swap(waiting);
                }

                deferred = std::move(waiting);
                for (auto &file : retry)
                {
                    LLVM_DEBUG(llvm::dbgs() << "JIT cache: " << file.path << " is compiled again, its imports declared\n";);
                    deferredDiagnostics.erase(file.path);
                    schedule(file.path, file.isMain, /*useCache=*/false, &declarations);
                }

                pool.wait();
            }

            // A file with a class another file reads by name through a base of it, compiled again so that the class has
            // its keys (classesReadElsewhere, #2624). Not under own, which refuses to read by a key known at run time
            while (!failed && compileOptions.memoryModel != MemoryModelOwn && scheduleReadElsewhere())
            {
                pool.wait();
                compileStale();
            }

            this->pool = nullptr;
        }

        // another file failed first: what the deferred ones said is all there is of them
        for (auto &[path, text] : deferredDiagnostics)
        {
            llvm::errs() << text;
        }

        if (failed)
        {
            return failure;
        }

        // what was compiled goes in the cache, with the declarations it was compiled against: known now that every
        // file is done
        for (auto &[path, node] : nodes)
        {
            if (!node.compiled)
            {
                continue;
            }

            for (auto &[hash, importPath] : node.manifest.interfaces)
            {
                auto found = nodes.find(importPath);
                hash = found != nodes.end() ? found->second.manifest.exportsHash : "-";
            }

            if (storeInCache(node.objectPath, node.manifestPath, node.manifest, *node.unit.object, node.declarations))
            {
                node.unit.objectPath = node.objectPath;
            }
        }

        if (llvm::sys::Process::GetEnv("TSLANG_JIT_DECLS_CHECK"))
        {
            checkDeclarations(jobs);
        }

        llvm::StringSet<> placed;
        place(mainPath, placed);
        return 0;
    }

    // TSLANG_JIT_DECLS_CHECK (a diagnostic, on a cold run): every file compiled is compiled again, each module it
    // imports declared from what its object exports (cachedDeclarations' route) instead of generated from its source,
    // and the files that do not compile that way are named. The two objects are not the same: the module's objects
    // hold what the declarations declare.
    void checkDeclarations(unsigned jobs)
    {
        std::mutex reportMutex;
        size_t checked = 0, failedCount = 0;
        std::vector<std::string> failedPaths;
        llvm::StdThreadPool pool(llvm::hardware_concurrency(jobs));
        for (auto &[path, node] : nodes)
        {
            if (!node.compiled || node.manifest.interfaces.empty())
            {
                continue;
            }

            pool.async([&, path = path, &node = node] {
                std::map<std::string, CompileOptions::ModuleDeclarations> declarations;
                for (auto &[hash, importPath] : node.manifest.interfaces)
                {
                    auto &imported = nodes[importPath];
                    if (!imported.declarations.empty())
                    {
                        declarations[importPath] = {imported.declarations, imported.manifest.reachedImports(),
                                                    imported.manifest.libraries};
                    }
                }

                auto tm = tmBuilder.createTargetMachine();
                if (!tm)
                {
                    llvm::consumeError(tm.takeError());
                    return;
                }

                Manifest manifest;
                JitUnit unit;
                auto result = compile(**tm, path, node.unit.isMain, manifest, unit, nullptr, &declarations);
                std::lock_guard<std::mutex> lock(reportMutex);
                checked++;
                if (result)
                {
                    failedCount++;
                    llvm::errs() << "JIT cache declarations check: " << path << " does not compile against them\n";
                    failedPaths.push_back(path);
                }
            });
        }

        pool.wait();
        llvm::errs() << "JIT cache declarations check: " << checked << " files, " << failedCount << " failed\n";

        // TSLANG_JIT_DECLS_CHECK=<file>: the files that failed are added to it too (a test run hides stderr)
        auto logPath = llvm::sys::Process::GetEnv("TSLANG_JIT_DECLS_CHECK");
        if (failedCount && logPath && *logPath != "1")
        {
            std::error_code ec;
            llvm::raw_fd_ostream log(*logPath, ec, llvm::sys::fs::OF_Append);
            for (auto &path : failedPaths)
            {
                log << path << "\n";
            }
        }
    }

  private:
    // true if it put a file on the pool
    bool scheduleReadElsewhere()
    {
        std::vector<std::pair<std::string, bool>> files;
        std::vector<const mlir::typescript::ModuleClassReads *> modules;
        for (auto &[path, node] : nodes)
        {
            files.push_back({path, node.unit.isMain});
            modules.push_back(&node.manifest.classReads);
        }

        std::vector<std::pair<std::string, bool>> again;
        for (auto [index, classes] : llvm::enumerate(mlir::typescript::classesReadElsewhere(modules)))
        {
            auto &given = classesReadByName[files[index].first];
            auto count = given.size();
            for (auto &name : classes)
            {
                if (!llvm::is_contained(given, name))
                {
                    given.push_back(name);
                }
            }

            if (given.size() != count)
            {
                again.push_back(files[index]);
            }
        }

        // (once every file's classes are known: compiling reads them)
        for (auto &[path, isMain] : again)
        {
            LLVM_DEBUG(llvm::dbgs() << "JIT cache: " << path << " is compiled again: another file reads its classes by name\n";);
            schedule(path, isMain, /*useCache=*/false);
        }

        return !again.empty();
    }

    // by path, the classes of a file another reads by name (CompileOptions::classesReadByName)
    std::map<std::string, std::vector<std::string>> classesReadByName;

    struct Node
    {
        JitUnit unit;
        std::vector<std::string> imports;
        Manifest manifest;
        // compiled in this run, not loaded from the cache: stored in it once every file is done (build)
        bool compiled = false;
        std::string objectPath;
        std::string manifestPath;
        // what its object exports (declarationsPath)
        std::string declarations;
        // the errors of a compile that may be tried again (compile's heldDiagnostics)
        std::string heldDiagnostics;
    };

    // The -mm=own files whose compile failed while a module they import was generated from its source, which tells
    // ownership inference nothing of what its functions destroy: compiled again once every other file is done, those
    // modules declared from what their objects export, facts and all (TSLANG 259: `this.front.load()` of an imported
    // `Front` ended a borrow of the caller's `this.device`). `reached`: every module it imports. By path, the errors held.
    struct Deferred
    {
        std::string path;
        bool isMain;
        std::vector<std::string> reached;
    };
    std::vector<Deferred> deferred;
    std::map<std::string, std::string> deferredDiagnostics;

    // The file's manifest is there, by the same compiler, and what it was compiled from is the same: it is loaded
    // from the cache, and its manifest lists what it imports.
    bool manifestCurrent(const std::string &path, bool isMain)
    {
        auto manifestPath = cachePaths(path, isMain).second;
        auto manifestOrErr = llvm::MemoryBuffer::getFile(manifestPath, /*IsText=*/true);
        Manifest manifest;
        if (!manifestOrErr || !manifest.parse((*manifestOrErr)->getBuffer()) || compilerId.empty() ||
            manifest.compiler != compilerId)
        {
            return false;
        }

        return !changedFile(manifest);
    }

    // The first file the object was compiled from that is not as it was, or one that is there now where an import was
    // looked for in vain; none: it is what compiling again would make, but for what it imports (interfacesCurrent)
    std::optional<std::string> changedFile(const Manifest &manifest)
    {
        for (auto &[hash, path] : manifest.deps)
        {
            if (fileHash(path) != hash)
            {
                return path;
            }
        }

        // (a module it imports is not there: the import may name another file now)
        for (auto &path : manifest.imports)
        {
            if (!llvm::sys::fs::exists(path))
            {
                return path;
            }
        }

        for (auto &path : manifest.absent)
        {
            if (llvm::sys::fs::exists(path))
            {
                return path;
            }
        }

        return std::nullopt;
    }

    // The modules in the cache now, and every one they import, from the same sources as then: what a file compiled in
    // this run imports of them is declared from what their objects export (declarationsPath) instead of generated from
    // their sources, which ran every body of every module it reaches. Chosen before anything is compiled, so what a
    // file is compiled against does not depend on which file was compiled first: the same cache, the same objects.
    // The program's manifest lists the modules, even when the program itself has changed since.
    std::map<std::string, CompileOptions::ModuleDeclarations> cachedDeclarations()
    {
        std::map<std::string, CompileOptions::ModuleDeclarations> cached;
        if (llvm::sys::Process::GetEnv("TSLANG_JIT_NO_DECLS"))
        {
            return cached;
        }

        auto readManifest = [&](const std::string &path, bool isMain, Manifest &manifest) {
            auto manifestOrErr = llvm::MemoryBuffer::getFile(cachePaths(path, isMain).second, /*IsText=*/true);
            return manifestOrErr && manifest.parse((*manifestOrErr)->getBuffer()) && !compilerId.empty() &&
                   manifest.compiler == compilerId;
        };

        Manifest program;
        if (!readManifest(mainPath, /*isMain=*/true, program))
        {
            return cached;
        }

        // each module whose own sources are those it was compiled from
        std::map<std::string, Manifest> current;
        std::map<std::string, std::string> texts;
        for (auto &path : program.reachedImports())
        {
            Manifest manifest;
            std::string text;
            if (!readManifest(path, /*isMain=*/false, manifest) ||
                changedFile(manifest) ||
                !loadDeclarations(cachePaths(path, /*isMain=*/false).first, manifest, text))
            {
                continue;
            }

            texts[path] = std::move(text);
            current[path] = std::move(manifest);
        }

        // ...and whose imports are too, declaring what they declared when it was compiled
        for (auto &[path, manifest] : current)
        {
            auto importsCurrent = llvm::all_of(manifest.interfaces, [&](auto &interface) {
                auto found = current.find(interface.second);
                return found != current.end() && found->second.exportsHash == interface.first;
            });

            if (importsCurrent && !texts[path].empty())
            {
                cached[path] = {texts[path], manifest.reachedImports(), manifest.libraries};
            }
        }

        return cached;
    }

    // On a cold run, the modules compiled earlier in this run (their objects' declarations kept in their nodes): a file
    // compiled now declares those from what they export instead of generating them from their sources, which ran every
    // body of every module it reaches again in each file importing it. Which modules are done depends on the order the
    // threads finish in, and the object does not: an import declared from its source and one declared from all of its
    // declarations (declareAllModuleDeclarations) give the same object (mlirGenClassSizeStaticField,
    // sortModuleSymbols). Every module the file reaches (importGraph) must be done, each with every module its
    // declarations were compiled against, or none is taken: a file that generated some from their sources and declared
    // others made a generic's instance twice (`Map<s32,s32>..instanceOf`). None: the file compiles as before, with
    // cachedModules. TSLANG_JIT_NO_FINISHED_DECLS=1: never.
    std::optional<std::map<std::string, CompileOptions::ModuleDeclarations>> finishedDeclarations(llvm::StringRef path)
    {
        // a cold run only: with modules from the cache, which are declared only as far as the file reaches them, the
        // object would depend on whether the others were done
        static const bool disabled = llvm::sys::Process::GetEnv("TSLANG_JIT_NO_FINISHED_DECLS").has_value() ||
                                     llvm::sys::Process::GetEnv("TSLANG_JIT_NO_DECLS").has_value();
        if (disabled || !cachedModules.empty())
        {
            return std::nullopt;
        }

        std::map<std::string, CompileOptions::ModuleDeclarations> declarations;

        // the finished modules, and the modules their declarations name
        std::map<std::string, std::pair<CompileOptions::ModuleDeclarations, std::vector<std::string>>> finished;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto &[nodePath, node] : nodes)
            {
                if (node.unit.isMain || node.declarations.empty() || declarations.count(nodePath))
                {
                    continue;
                }

                auto reached = node.manifest.reachedImports();
                finished[nodePath] = {{node.declarations, reached, node.manifest.libraries}, reached};
            }
        }

        for (auto added = true; added;)
        {
            added = false;
            for (auto &[finishedPath, entry] : finished)
            {
                if (declarations.count(finishedPath) ||
                    !llvm::all_of(entry.second, [&](const std::string &import) { return declarations.count(import) > 0; }))
                {
                    continue;
                }

                declarations[finishedPath] = entry.first;
                added = true;
            }
        }

        // every module the file reaches, or none
        llvm::StringSet<> reached;
        std::vector<std::string> pending;
        auto file = importGraph.find(path.str());
        if (file == importGraph.end() || file->second.empty())
        {
            return std::nullopt;
        }

        pending = file->second;
        while (!pending.empty())
        {
            auto import = pending.back();
            pending.pop_back();
            if (!reached.insert(import).second)
            {
                continue;
            }

            if (!declarations.count(import))
            {
                return std::nullopt;
            }

            auto found = importGraph.find(import);
            if (found != importGraph.end())
            {
                pending.insert(pending.end(), found->second.begin(), found->second.end());
            }
        }

        return declarations;
    }

    // The modules the program reaches, each file's imports read from its text (directSourceImports), the files
    // read at the same time. None if they make a cycle, or if one imports the program.
    std::vector<std::string> scanImports(llvm::ThreadPoolInterface &pool)
    {
        std::mutex scanMutex;
        std::map<std::string, std::vector<std::string>> graph;
        std::function<void(const std::string &)> visit = [&](const std::string &path) {
            {
                std::lock_guard<std::mutex> lock(scanMutex);
                if (!graph.try_emplace(path).second)
                {
                    return;
                }
            }

            pool.async([&, path] {
                auto context = createMLIRContext();
                context->disableMultithreading();
                auto options = compileOptions;
                options.isJit = false;
                auto imports = typescript::directSourceImports(*context, path, options);
                {
                    std::lock_guard<std::mutex> lock(scanMutex);
                    graph[path] = imports;
                }

                for (auto &import : imports)
                {
                    visit(import);
                }
            });
        };

        visit(mainPath);
        pool.wait();
        importGraph = graph;

        // a file met again on the way down is a cycle
        std::map<std::string, int> state;
        std::function<bool(const std::string &)> acyclic = [&](const std::string &path) {
            auto &visiting = state[path];
            if (visiting)
            {
                return visiting == 2;
            }

            visiting = 1;
            for (auto &import : graph[path])
            {
                if (!acyclic(import))
                {
                    return false;
                }
            }

            state[path] = 2;
            return true;
        };

        if (!acyclic(mainPath))
        {
            LLVM_DEBUG(llvm::dbgs() << "JIT cache: the imports make a cycle, the program's file is compiled first\n";);
            return {};
        }

        // the biggest first: the longest to compile, started last they were the last to end
        std::vector<std::pair<uint64_t, std::string>> sized;
        for (auto &[path, imports] : graph)
        {
            if (path != mainPath)
            {
                uint64_t size = 0;
                llvm::sys::fs::file_size(path, size);
                sized.push_back({size, path});
            }
        }

        std::stable_sort(sized.begin(), sized.end(), [](auto &a, auto &b) { return a.first > b.first; });
        std::vector<std::string> files;
        for (auto &[size, path] : sized)
        {
            files.push_back(path);
        }

        return files;
    }

    // the declarations a file loaded from the cache was compiled against are those of the modules it imports now
    bool interfacesCurrent(const Node &node)
    {
        for (auto &[hash, path] : node.manifest.interfaces)
        {
            auto found = nodes.find(path);
            if (found == nodes.end() || found->second.manifest.exportsHash != hash)
            {
                return false;
            }
        }

        return true;
    }

    // useCache false: compiled again, though the cache has it (build)
    // retryDeclarations: a deferred file compiled again, its imports declared from these (build)
    void schedule(const std::string &path, bool isMain, bool useCache,
                  const std::map<std::string, CompileOptions::ModuleDeclarations> *retryDeclarations = nullptr)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            // loaded already, or on the way: an import cycle, or a module importing the program
            if (failed || (!nodes.try_emplace(path).second && useCache))
            {
                return;
            }
        }

        pool->async([this, path, isMain, useCache, retryDeclarations] {
            Node node;
            int result;
            // the pool keeps what a task throws in a future nobody reads: said here instead, or the
            // file would be left without an object (a build without exceptions has none to catch)
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
            try
            {
                result = produce(path, isMain, useCache, node, retryDeclarations);
            }
            catch (const std::exception &e)
            {
                llvm::WithColor::error(llvm::errs(), "tslang") << "failed to compile '" << path << "', error: " << e.what() << "\n";
                result = -1;
            }
            catch (...)
            {
                llvm::WithColor::error(llvm::errs(), "tslang") << "failed to compile '" << path << "'\n";
                result = -1;
            }
#else
            result = produce(path, isMain, useCache, node, retryDeclarations);
#endif

            std::vector<std::string> next;
            {
                std::lock_guard<std::mutex> lock(mutex);
                // tried again once every other file is done (deferred)
                if (result && !retryDeclarations && !node.heldDiagnostics.empty())
                {
                    deferred.push_back({path, isMain, node.manifest.reachedImports()});
                    deferredDiagnostics[path] = std::move(node.heldDiagnostics);
                    return;
                }

                if (result)
                {
                    if (!failed)
                    {
                        failed = true;
                        failure = result;
                    }

                    return;
                }

                next = node.imports;
                nodes[path] = std::move(node);
            }

            for (auto &import : next)
            {
                schedule(canonicalPath(import), /*isMain=*/false, /*useCache=*/true);
            }
        });
    }

    void place(const std::string &path, llvm::StringSet<> &placed)
    {
        if (!placed.insert(path).second)
        {
            return;
        }

        auto &node = nodes[path];
        // what it imports first: their objects are loaded, and their constructors run, before its own
        for (auto &import : node.imports)
        {
            place(canonicalPath(import), placed);
        }

        units.push_back(std::move(node.unit));
    }

    // the unit of one file, from the cache or compiled, and what it imports
    int produce(const std::string &path, bool isMain, bool useCache, Node &node,
                const std::map<std::string, CompileOptions::ModuleDeclarations> *retryDeclarations = nullptr)
    {
        auto &unit = node.unit;
        std::unique_ptr<llvm::TargetMachine> tm;
        {
            auto tmOrError = tmBuilder.createTargetMachine();
            if (!tmOrError)
            {
                auto err = tmOrError.takeError();
                llvm::WithColor::error(llvm::errs(), "tslang") << "failed to create a TargetMachine for the host, error: " << err << "\n";
                llvm::consumeError(std::move(err));
                return -1;
            }

            tm = std::move(*tmOrError);
        }

        unit.sourcePath = path;
        unit.isMain = isMain;

        auto [objectPath, manifestPath] = cachePaths(path, isMain);

        auto &manifest = node.manifest;
        node.objectPath = objectPath;
        node.manifestPath = manifestPath;
        if (useCache && loadFromCache(objectPath, manifestPath, manifest, unit, node.declarations))
        {
            unit.objectPath = objectPath;
        }
        else
        {
            manifest = Manifest();
            // (the errors of a first compile held: it may be tried again, deferred)
            if (auto result = compile(*tm, path, isMain, manifest, unit, &node.declarations, retryDeclarations,
                                      retryDeclarations ? nullptr : &node.heldDiagnostics))
            {
                return result;
            }

            node.compiled = true;
        }

        unit.objectHash = manifest.objectHash;
        unit.initFunction = manifest.initFunction;
        unit.hasGCtorsMethod = manifest.hasGCtorsMethod;
        node.imports = manifest.imports;
        return 0;
    }

    // Everything that changes what a file compiles into, but the files themselves (the manifest's
    // deps) and the compiler (its `compiler`).
    std::string optionsKey(bool isMain)
    {
        std::string key;
        llvm::raw_string_ostream os(key);
        os << (isMain ? "main " + mainFuncName.getValue() : std::string("import")) << "\n";
        os << "mm=" << compileOptions.memoryModel << " atomic-rc=" << compileOptions.atomicRC << " opt=" << enableOpt.getValue() << " opt_level=" << optLevel.getValue()
           << " size_level=" << sizeLevel.getValue() << " di=" << compileOptions.generateDebugInfo
           << " lldb=" << compileOptions.lldbDebugInfo << " no-default-lib=" << compileOptions.noDefaultLib
           << " builtins=" << compileOptions.enableBuiltins << " strict-null-checks=" << compileOptions.strictNullChecks
           << " fast-math=" << compileOptions.enableFastMath << " fast-reductions=" << compileOptions.fastReductions << " alias-tags=" << compileOptions.aliasTags << " loop-splitting=" << compileOptions.loopSplitting << " gctors-as-method=" << compileOptions.appendGCtorsToMethod
           << " jsx=" << compileOptions.jsxMode << " jsx-factory=" << compileOptions.jsxFactory
           << " jsx-fragment-factory=" << compileOptions.jsxFragmentFactory
           << " embed-declarations=" << compileOptions.embedExportDeclarations
           << " verify-ownership=" << verifyOwnership.getValue() << " own-skip-inference=" << ownSkipInference.getValue()
           << " own-fallback=" << static_cast<int>(compileOptions.ownFallback) << " own-report=" << ownReport.getValue()
           << " no-stack-promotion=" << noStackPromotion.getValue()
           << " no-string-append-builder=" << noStringAppendBuilder.getValue()
           << " stack-promotion-max-object=" << stackPromotionMaxObject.getValue()
           << " stack-promotion-max-frame=" << stackPromotionMaxFrame.getValue()
           << "\n";
        os << "export=" << llvm::join(compileOptions.exportFilters, ",") << "\n";
        // what closes an own program (closeJitProgram, #1477): the libraries it loads and the other modules' facts
        // it is given
        os << "shared-libs=" << llvm::join(clSharedLibs, ",") << " own-facts=" << llvm::join(ownFacts, ",") << "\n";
        os << "default-lib=" << compileOptions.defaultDeclarationTSFile << "\n";
        // the GPUs gpuLaunch's kernels are compiled for (tslang/gpu.cpp): their code is in the object. As opts.cpp
        // resolved --gpu-arch / TSLANG_GPU_ARCH; empty = the defaults, which go with the compiler
        os << "gpu-arch=" << llvm::join(compileOptions.gpuArchs, ",") << "\n";
        os << "target=" << tmBuilder.getTargetTriple().str() << " cpu=" << tmBuilder.getCPU()
           << " features=" << tmBuilder.getFeatures().getString() << "\n";
        return key;
    }

    std::pair<std::string, std::string> cachePaths(llvm::StringRef path, bool isMain)
    {
        llvm::SmallString<256> objectPath;
        if (jitCacheDir.empty())
        {
            objectPath = llvm::sys::path::parent_path(path);
            llvm::sys::path::append(objectPath, JIT_CACHE_DIR);
        }
        else
        {
            objectPath = jitCacheDir.getValue();
        }

        auto name = llvm::sys::path::filename(path).str() + "." + hashString(path.str() + "\n" + optionsKey(isMain));
        name += tmBuilder.getTargetTriple().isOSBinFormatCOFF() ? ".obj" : ".o";
        llvm::sys::path::append(objectPath, name);

        auto objectPathStr = objectPath.str().str();
        return {objectPathStr, objectPathStr + ".deps"};
    }

    // the hash of a file's content, or empty if it cannot be read; once per file and run
    std::string fileHash(llvm::StringRef path)
    {
        {
            std::lock_guard<std::mutex> lock(hashMutex);
            auto it = fileHashes.find(path);
            if (it != fileHashes.end())
            {
                return it->second;
            }
        }

        std::string hash;
        auto fileOrErr = llvm::MemoryBuffer::getFile(path, /*IsText=*/false, /*RequiresNullTerminator=*/false);
        if (fileOrErr)
        {
            hash = hashString((*fileOrErr)->getBuffer());
        }

        std::lock_guard<std::mutex> lock(hashMutex);
        fileHashes[path] = hash;
        return hash;
    }

    bool loadFromCache(llvm::StringRef objectPath, llvm::StringRef manifestPath, Manifest &manifest, JitUnit &unit,
                       std::string &declarations)
    {
        auto manifestOrErr = llvm::MemoryBuffer::getFile(manifestPath, /*IsText=*/true);
        if (!manifestOrErr || !manifest.parse((*manifestOrErr)->getBuffer()))
        {
            manifest = Manifest();
            return false;
        }

        auto stale = [&](llvm::StringRef why) {
            LLVM_DEBUG(llvm::dbgs() << "JIT cache: " << objectPath << " is out of date: " << why << "\n";);
            (void)why;
            manifest = Manifest();
            return false;
        };

        if (compilerId.empty() || manifest.compiler != compilerId)
        {
            return stale("compiled by another tslang");
        }

        if (auto changed = changedFile(manifest))
        {
            return stale(*changed);
        }

        // Volatile: read, not mapped, so another run can still replace the file while this one runs
        auto objectOrErr = llvm::MemoryBuffer::getFile(objectPath, /*IsText=*/false, /*RequiresNullTerminator=*/false,
                                                       /*IsVolatile=*/true);
        if (!objectOrErr || hashString((*objectOrErr)->getBuffer()) != manifest.objectHash)
        {
            return stale("the object is missing or is not the one compiled");
        }

        if (!loadDeclarations(objectPath, manifest, declarations))
        {
            return stale("the declarations are missing or are not the ones compiled");
        }

        LLVM_DEBUG(llvm::dbgs() << "JIT cache: using " << objectPath << "\n";);
        unit.object = std::move(*objectOrErr);
        return true;
    }

    // true if the object is now in the cache folder
    // what the object exports, as it was compiled (declarationsPath; none written when it exports nothing)
    bool loadDeclarations(llvm::StringRef objectPath, const Manifest &manifest, std::string &declarations)
    {
        declarations.clear();
        if (manifest.declarationsHash == hashString(""))
        {
            return true;
        }

        auto declarationsOrErr = llvm::MemoryBuffer::getFile(declarationsPath(objectPath), /*IsText=*/false,
                                                             /*RequiresNullTerminator=*/false, /*IsVolatile=*/true);
        if (!declarationsOrErr || hashString((*declarationsOrErr)->getBuffer()) != manifest.declarationsHash)
        {
            return false;
        }

        declarations = (*declarationsOrErr)->getBuffer().str();
        return true;
    }

    bool storeInCache(llvm::StringRef objectPath, llvm::StringRef manifestPath, const Manifest &manifest,
                      const llvm::MemoryBuffer &object, llvm::StringRef declarations)
    {
        // Without a compiler to tell one build from another, the object could outlive the build it
        // belongs to: better compiled again every time.
        if (compilerId.empty())
        {
            return false;
        }

        // Nowhere to write it (a read-only folder, say) is not an error: the program still runs,
        // it is compiled again next time.
        if (llvm::sys::fs::create_directories(llvm::sys::path::parent_path(objectPath)) ||
            !writeFileAtomically(objectPath, object.getBuffer()) ||
            (!declarations.empty() && !writeFileAtomically(declarationsPath(objectPath), declarations)) ||
            !writeFileAtomically(manifestPath, manifest.str()))
        {
            LLVM_DEBUG(llvm::dbgs() << "JIT cache: could not write " << objectPath << "\n";);
            return false;
        }

        LLVM_DEBUG(llvm::dbgs() << "JIT cache: wrote " << objectPath << "\n";);
        return true;
    }

    int compile(llvm::TargetMachine &tm, llvm::StringRef path, bool isMain, Manifest &manifest, JitUnit &unit,
                std::string *declarationsOut = nullptr,
                const std::map<std::string, CompileOptions::ModuleDeclarations> *moduleDeclarations = nullptr,
                std::string *heldDiagnostics = nullptr)
    {
        LLVM_DEBUG(llvm::dbgs() << "JIT cache: compiling " << path << "\n";);

        // An imported module is compiled as `--emit=obj` compiles a module linked beside the
        // program: no entry point, its top level run from its global constructors, and what it
        // imports declared only - those have objects of their own.
        auto options = compileOptions;
        if (!isMain)
        {
            options.isJit = false;
            options.generateEntryPoint = false;
            options.compiledAsImport = true;
        }

        // the modules the cache had when the run started, and those compiled earlier in this run, are declared from
        // what their objects export (cachedModules, finishedDeclarations)
        if (moduleDeclarations)
        {
            options.moduleDeclarations = *moduleDeclarations;
        }
        else if (auto finished = finishedDeclarations(path))
        {
            // all of them: what declaring only the reached statements leaves out (a class nothing names, with a
            // field whose generic type brings the `any` helpers of Error) its source brings in
            options.moduleDeclarations = std::move(*finished);
            options.declareAllModuleDeclarations = true;
        }
        else
        {
            options.moduleDeclarations = cachedModules;
        }

        std::unique_ptr<mlir::MLIRContext> context;
        std::unique_ptr<llvm::SourceMgr> sourceMgr;
        mlir::OwningOpRef<mlir::ModuleOp> module;
        auto generate = [&]() {
            options.sourceImports.clear();
            options.directImports.clear();
            options.importsNotFoundAt.clear();
            options.importResolutionFiles.clear();
            options.sharedLibraryImports.clear();
            options.importCycle = false;
            module = nullptr;
            context = createMLIRContext();
            // The program's file compiles alone - what else there is to compile is known from its
            // manifest - so its passes keep the context's threads. The modules are compiled at the
            // same time, one thread each: no pool of threads of their own.
            if (!isMain)
            {
                context->disableMultithreading();
            }
            sourceMgr = std::make_unique<llvm::SourceMgr>();
            auto generationTiming = compileTiming().nest("MLIR generation");
            return compileTypeScriptFileIntoMLIR(*context, path, *sourceMgr, module, options);
        };

        // compiled again with these: its warnings are said already
        if (auto found = classesReadByName.find(path.str()); found != classesReadByName.end() && !found->second.empty())
        {
            options.classesReadByName = found->second;
            options.disableWarnings = true;
        }

        if (auto error = generate())
        {
            return error;
        }

        // A module in an import cycle cannot be compiled by itself when the other side of the
        // cycle has code at its top level - the same holds for `--emit=obj`. So a program whose
        // imports lead back to a file on the way is compiled as the JIT without the cache
        // compiles it: one module, the imported files included with their bodies, an object that
        // needs no other.
        if (isMain && options.importCycle)
        {
            LLVM_DEBUG(llvm::dbgs() << "JIT cache: " << path << " has an import cycle, compiled as one module\n";);
            options.jitCache = false;
            if (auto error = generate())
            {
                return error;
            }

            options.sourceImports.clear();
        }

        manifest.classReads = mlir::typescript::collectModuleClassReads(*module);

        // the modules it imports: their declarations, not their sources (Manifest::interfaces); the hashes are
        // filled in once every file is done (build). Known before the passes: a file that fails there waits for them
        llvm::StringSet<> depPaths;
        for (auto &import : options.sourceImports)
        {
            auto importPath = canonicalPath(import);
            if (depPaths.insert(importPath).second)
            {
                manifest.interfaces.push_back({"", importPath});
            }
        }

        // Under own, a module it imports generated from its source - compiled now, beside it - tells ownership
        // inference nothing of what its functions destroy: what the passes say is held, and the file compiled again
        // once that module's object, and what it exports, is there (deferred, TSLANG 259)
        if (heldDiagnostics && options.memoryModel == MemoryModelOwn &&
            llvm::any_of(options.sourceImports,
                         [&](const std::string &import) { return !options.moduleDeclarations.count(canonicalPath(import)); }))
        {
            options.heldPassDiagnostics = heldDiagnostics;
        }

        // the program's file importing no .ts module: the whole program, under own as an executable is (#1477)
        if (isMain)
        {
            closeJitProgram(*module, options);
        }

        if (auto error = runMLIRPasses(*context, *sourceMgr, module, options))
        {
            return error;
        }

        manifest.compiler = compilerId;
        // (one a library declares is not loaded)
        for (auto &import : options.directImports)
        {
            if (llvm::is_contained(options.sourceImports, import))
            {
                manifest.imports.push_back(import);
            }
        }

        manifest.hasGCtorsMethod = isMain && (*module).lookupSymbol(MLIR_GCTORS) != nullptr;

        // What it was compiled from: every source file read - itself, the files it references,
        // the modules it imports (their declarations are compiled into it), lib.d.ts - and the
        // libraries it imports, whose declarations it was compiled against.
        auto addDep = [&](llvm::StringRef depPath, std::string hash) {
            if (!hash.empty() && depPaths.insert(depPath).second)
            {
                manifest.deps.push_back({hash, depPath.str()});
            }
        };

        for (unsigned id = 1; id <= sourceMgr->getNumBuffers(); id++)
        {
            auto *buffer = sourceMgr->getMemoryBuffer(id);
            llvm::SmallString<256> depPath(buffer->getBufferIdentifier());
            llvm::sys::fs::make_absolute(depPath);
            // only files: generated sources (a library's declarations, say) come from a file named below
            if (!llvm::sys::fs::is_regular_file(depPath))
            {
                continue;
            }

            // what was read is what it was compiled from, even if the file changed since; an imported module's
            // source is skipped (addDep): it is in by its declarations
            auto hash = hashString(buffer->getBuffer());
            addDep(canonicalPath(depPath), hash);
        }

        for (auto &library : options.sharedLibraryImports)
        {
            addDep(library, fileHash(library));
            // ...and the declarations read from beside it
            auto declarations = typescript::libraryDeclarationsPath(library);
            addDep(declarations, fileHash(declarations));
        }

        // how its imports were resolved: a package's package.json, and where there was nothing
        for (auto &file : options.importResolutionFiles)
        {
            addDep(file.getKey(), fileHash(file.getKey()));
        }

        for (auto &path : options.importsNotFoundAt)
        {
            manifest.absent.push_back(path.getKey().str());
        }

        llvm::sort(manifest.absent);

        // the libraries whose borrow facts decided what went on the stack (borrowfacts.cpp)
        for (auto &library : options.importedBorrowFactsFiles)
        {
            addDep(library, fileHash(library));
        }

        // ...and those whose own facts decided what -mm=own accepted and erased (borrowfacts.cpp)
        for (auto &library : options.importedOwnFactsFiles)
        {
            addDep(library, fileHash(library));
        }

        registerMLIRDialects(*module);

        llvm::LLVMContext llvmContext;
        auto translationTiming = compileTiming().nest("Translation to LLVM IR");
        auto llvmModule = mlir::translateModuleToLLVMIR(*module, llvmContext);
        translationTiming.stop();
        if (!llvmModule)
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to emit LLVM IR\n";
            return -1;
        }

        // what an importer of a library would read: a module run here is in no library, but what it declares is
        // what the modules importing it were compiled against
        auto declarations = takeLibraryDeclarations(*llvmModule, "");
        manifest.declarationsHash = hashString(declarations);
        manifest.exportsHash = manifest.declarationsHash;
        if (!options.embedExportDeclarations || !options.exportFilters.empty())
        {
            auto sources = manifest.declarationsHash;
            for (auto &[hash, path] : manifest.deps)
            {
                sources += "\n" + hash;
            }

            manifest.exportsHash = hashString(sources);
        }

        if (declarationsOut)
        {
            *declarationsOut = declarations;
        }

        for (auto &library : options.sharedLibraryImports)
        {
            manifest.libraries.push_back({library, !llvm::is_contained(options.staticSharedLibraryImports, library)});
        }

        llvmModule->setDataLayout(tm.createDataLayout());
        llvmModule->setTargetTriple(tm.getTargetTriple());

        auto optimizationTiming = compileTiming().nest("LLVM optimization");
        removeUnusedDefinitions(*llvmModule);
        sortModuleSymbols(*llvmModule);
        auto optPipeline = getTransformer(enableOpt, optLevel, sizeLevel, options, &tm);
        auto optimizationError = optPipeline(llvmModule.get());
        optimizationTiming.stop();
        if (auto err = std::move(optimizationError))
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to optimize LLVM IR, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return -1;
        }

        addJitImageStart(*llvmModule);

        if (isMain)
        {
            // after the optimizer, so it cannot inline an entry with debug info into a thunk without any
            if (auto err = addEntryThunk(*llvmModule, mainFuncName.getValue()))
            {
                llvm::WithColor::error(llvm::errs(), "tslang") << err << "\n";
                llvm::consumeError(std::move(err));
                return -1;
            }
        }

        weakenComdatDefinitions(*llvmModule);
        manifest.initFunction = moveGlobalCtorsIntoFunction(*llvmModule, JIT_INIT_PREFIX + hashString(path));
        sortModuleSymbols(*llvmModule);

        llvm::orc::SimpleCompiler compiler(tm);
        auto objectOrErr = compiler(*llvmModule);
        if (!objectOrErr)
        {
            auto err = objectOrErr.takeError();
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to compile '" << path << "', error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return -1;
        }

        unit.object = std::move(*objectOrErr);
        manifest.objectHash = hashString(unit.object->getBuffer());
        return 0;
    }

    const CompileOptions &compileOptions;
    llvm::orc::JITTargetMachineBuilder &tmBuilder;
    std::vector<JitUnit> &units;
    std::string compilerId;
    llvm::StringMap<std::string> fileHashes;
    std::mutex hashMutex;

    llvm::ThreadPoolInterface *pool = nullptr;
    std::mutex mutex;
    std::string mainPath;
    // the modules the cache had when the run started, by canonical path (cachedDeclarations)
    std::map<std::string, CompileOptions::ModuleDeclarations> cachedModules;
    std::map<std::string, Node> nodes;
    // each file's imports, as the cold run read them from the texts (scanImports): none when it did not
    std::map<std::string, std::vector<std::string>> importGraph;
    bool failed = false;
    int failure = 0;
};

} // namespace

std::string jitCompilerId(const char *argv0)
{
    // a rebuilt compiler compiles differently: its objects are not these
    auto executable = llvm::sys::fs::getMainExecutable(argv0, reinterpret_cast<void *>(&canonicalPath));
    llvm::sys::fs::file_status status;
    if (executable.empty() || llvm::sys::fs::status(executable, status))
    {
        return "";
    }

    return llvm::utohexstr(status.getSize(), true) + "-" +
           llvm::utohexstr(status.getLastModificationTime().time_since_epoch().count(), true);
}

int buildJitUnits(const char *argv0, llvm::StringRef mainFile, const CompileOptions &compileOptions,
                  llvm::orc::JITTargetMachineBuilder &tmBuilder, std::vector<JitUnit> &units)
{
    JitUnitBuilder builder(argv0, compileOptions, tmBuilder, units);
    return builder.build(mainFile);
}
