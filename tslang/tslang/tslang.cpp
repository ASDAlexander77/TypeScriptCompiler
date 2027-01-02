#include "TypeScript/DiagnosticHelper.h"
#include "TypeScript/Version.h"
#include "TypeScript/Config.h"
#include "TypeScript/TypeScriptDialect.h"
#include "TypeScript/TypeScriptOps.h"
#include "TypeScript/MLIRGen.h"
#include "TypeScript/ProgramClassFacts.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Dialect/Func/Extensions/AllExtensions.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Debug/Counter.h"
#include "mlir/Support/Timing.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#ifdef ENABLE_ASYNC
#include "mlir/Dialect/Async/IR/Async.h"
#endif

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/Signals.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/CodeGen/CommandFlags.h"

// Obj/ASM
#include "llvm/Support/TargetSelect.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/Pass.h"
#include "llvm/InitializePasses.h"

#include "TypeScript/TypeScriptCompiler/Defines.h"
#include "TypeScript/DataStructs.h"
#include "TypeScript/Defines.h"

#include "programbuild.h"

#ifdef _MSC_VER
#include "llvm/Support/Allocator.h"

namespace llvm::sys::windows
{
// LLVMSupport (llvm/Support/Windows/WindowsSupport.h, which can't follow <windows.h>): the command line as UTF-8
std::error_code GetCommandLineArguments(SmallVectorImpl<const char *> &Args, BumpPtrAllocator &Alloc);
}

#include <crtdbg.h>
#include <stdlib.h>
#include <windows.h>
#endif

#define DEBUG_TYPE "tslang"

namespace cl = llvm::cl;

// From TypeScript/ObjDumper.h, whose llvm/BinaryFormat/COFF.h collides with <windows.h> macros
namespace Dump
{
    std::vector<std::pair<std::string, std::string>> readCStringSymbols(llvm::StringRef, llvm::StringRef);
}

CompileOptions prepareOptions();
void readBorrowFacts(CompileOptions &);
bool readOwnFacts(CompileOptions &);
void readLibraryKeysAdapters(CompileOptions &);
void addOwnFactsOfObject(std::string &facts, std::vector<std::string> &files, const std::string &objectFile);
std::string getDefaultOutputFileName(enum Action);
std::string getDefaultExt(enum Action);
std::string getDefaultLibPath();
int compileTypeScriptFileIntoMLIR(mlir::MLIRContext &, llvm::SourceMgr &, mlir::OwningOpRef<mlir::ModuleOp> &, CompileOptions&);
int compileTypeScriptFileIntoMLIR(mlir::MLIRContext &, llvm::StringRef, llvm::SourceMgr &, mlir::OwningOpRef<mlir::ModuleOp> &, CompileOptions&);
int runMLIRPasses(mlir::MLIRContext &, llvm::SourceMgr &, mlir::OwningOpRef<mlir::ModuleOp> &, CompileOptions&);
int createVSCodeFolder(int, char **);
int createCMakeFolder(int, char **);
int installDefaultLib(int, char **);
std::string getDefaultLibSubDir(bool, bool, const char *, const llvm::Triple &);
int dumpAST();
int applyProjectConfig(bool);
int dumpLLVMIR(mlir::ModuleOp, CompileOptions&);
int dumpObjOrAssembly(int, char **, enum Action, std::string, mlir::ModuleOp, CompileOptions&);
int dumpObjOrAssembly(int, char **, mlir::ModuleOp, CompileOptions&);
void prepareCodeGeneration();
int buildExe(int, char **, std::string, CompileOptions&, const std::vector<std::string> &);
std::string readObjectDeclarations(llvm::StringRef);
int runJit(int, char **, mlir::ModuleOp, CompileOptions&);
int runJitCached(int, char **, CompileOptions&);

extern llvm::cl::list<std::string> objs;
extern llvm::cl::list<std::string> libs;
extern llvm::cl::list<std::string> ownFacts;
extern llvm::cl::list<std::string> clSharedLibs;
// the libraries --shared-libs names, counted before the JIT adds the runtime and the default library to them
static size_t userSharedLibraries = 0;

// -mm=own under the JIT: the program's module, when it imports no .ts module, loads no library (by --shared-libs or
// itself) and is given no other module's facts, is the whole program, as an executable built from source is
// (programClosed in main): its classes are extended by none but its own, so a virtual call's methods are those it
// has (#1477). The runtime and the default library the JIT loads are those an executable links. The JIT with its
// cache (jitcache.cpp) and without both ask this of the module the JIT enters.
bool closeJitProgram(mlir::ModuleOp module, CompileOptions &compileOptions)
{
    if (compileOptions.memoryModel != MemoryModelOwn || !compileOptions.isJit || !compileOptions.sourceImports.empty() ||
        !compileOptions.sharedLibraryImports.empty() || compileOptions.importsSharedLibrary ||
        compileOptions.importCycle || !objs.empty() || !libs.empty() || !ownFacts.empty() || userSharedLibraries)
    {
        return false;
    }

    auto loadsLibrary = false;
    module.walk([&](mlir::typescript::LoadLibraryPermanentlyOp) { loadsLibrary = true; });
    llvm::StringSet<> extendedOutside;
    if (loadsLibrary || !mlir::typescript::collectClassesExtendedOutside(module, extendedOutside))
    {
        return false;
    }

    std::vector<std::string> names;
    for (auto &entry : extendedOutside)
    {
        names.push_back(entry.getKey().str());
    }

    llvm::sort(names);
    compileOptions.programClosed = true;
    compileOptions.classesExtendedOutside = names;
    return true;
}

// --mlir-timing: where a compilation spends its time - MLIR generation, each MLIR pass, the
// translation to LLVM IR, LLVM's optimizations and code emission - printed when the compiler
// exits. Without the option the scopes are empty and cost nothing. First called after the command
// line is parsed.
static mlir::DefaultTimingManager &compileTimingManager()
{
    static mlir::DefaultTimingManager manager;
    return manager;
}

mlir::TimingScope &compileTiming()
{
    static mlir::TimingScope root =
        (mlir::applyDefaultTimingManagerCLOptions(compileTimingManager()), compileTimingManager().getRootScope());
    return root;
}

// Prints the report now. The JIT calls it before it runs the program: the program's time is not
// the compiler's, and the JIT ends the process without running destructors.
void reportCompileTiming()
{
    compileTiming().stop();
    compileTimingManager().print();
    compileTimingManager().setEnabled(false);
}

extern cl::OptionCategory ObjOrAssemblyCategory;
extern cl::opt<std::string> TargetTriple;
cl::OptionCategory TypeScriptCompilerCategory("Compiler Options");
cl::OptionCategory TypeScriptCompilerDebugCategory("Debugging Options");
cl::OptionCategory TypeScriptCompilerBuildCategory("Executable/Shared Library Build Options (used with --emit=exe and --emit=dll)");

cl::opt<std::string> inputFilename(cl::Positional, cl::desc("<input TypeScript>"), cl::init("-"), cl::value_desc("filename"), cl::cat(TypeScriptCompilerCategory));
// must stay declared after inputFilename: positional options match in declaration order, and an unbounded list has to be last
cl::list<std::string> programArgs(cl::Positional, cl::desc("<program arguments>... (--emit=jit: passed to 'main' after the input file, which is argv[0]; put them after '--' if they start with '-')"), cl::ZeroOrMore, cl::cat(TypeScriptCompilerCategory));
cl::opt<std::string> outputFilename("o", cl::desc("Output filename"), cl::value_desc("filename"), cl::cat(TypeScriptCompilerCategory));

cl::opt<enum Action> emitAction("emit", cl::desc("The kind of output to produce (default: jit)"),
                                       cl::values(clEnumValN(DumpAST, "ast", "output AST dump")),
                                       cl::values(clEnumValN(DumpMLIR, "mlir", "output MLIR dump")),
                                       cl::values(clEnumValN(DumpMLIRAffine, "mlir-affine", "output MLIR dump after affine lowering")),
                                       cl::values(clEnumValN(DumpMLIRLLVM, "mlir-llvm", "output MLIR dump after LLVM lowering")),
                                       cl::values(clEnumValN(DumpLLVMIR, "llvm", "output LLVM IR dump")),
                                       cl::values(clEnumValN(DumpByteCode, "bc", "output LLVM bitcode")),
                                       cl::values(clEnumValN(DumpObj, "obj", "output object file")),
                                       cl::values(clEnumValN(DumpAssembly, "asm", "output assembly file")),
#ifdef WIN32                                       
                                       cl::values(clEnumValN(BuildExe, "exe", "build executable (.exe) file")),
#else                                       
                                       cl::values(clEnumValN(BuildExe, "exe", "build executable file")),
#endif
#ifdef WIN32                                       
                                       cl::values(clEnumValN(BuildDll, "dll", "build dynamic-link library (.dll) file")),
#else                                       
                                       cl::values(clEnumValN(BuildDll, "dll", "build shared library (.so/.dylib) file")),
#endif
                                       cl::values(clEnumValN(RunJIT, "jit", "compile in memory and run the program, by calling its main function (default)")),
                                       cl::values(clEnumValN(Check, "check", "check the file: report the errors and warnings a build would, and write nothing (for editors)")),
                                       cl::init(RunJIT),
                                       cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> enableOpt{"opt", cl::desc("Enable optimizations (on by default with --emit=jit, unless --opt_level=0 or --di; --opt=false turns it off)"), cl::init(false), cl::cat(TypeScriptCompilerCategory), cl::cat(TypeScriptCompilerCategory)};

cl::opt<int> optLevel{"opt_level", cl::desc("Optimization level, with --opt (default: 3)"), cl::ZeroOrMore, cl::value_desc("0-3"), cl::init(3), cl::cat(TypeScriptCompilerCategory)};
cl::opt<int> sizeLevel{"size_level", cl::desc("Optimize for size, with --opt: 0 - for speed, at --opt_level (default), 1 - for size (-Os), 2 - for the smallest size (-Oz)"), cl::ZeroOrMore, cl::value_desc("0-2"), cl::init(0), cl::cat(TypeScriptCompilerCategory)};

// dump obj
cl::list<std::string> clSharedLibs{"shared-libs", cl::desc("Shared libraries to load before the program runs, comma separated (used with --emit=jit)"), cl::ZeroOrMore, cl::MiscFlags::CommaSeparated,
                                   cl::cat(TypeScriptCompilerCategory)};

cl::opt<std::string> mainFuncName{"e", cl::desc("--emit=jit: the function to call (default: main)"), cl::value_desc("function name"), cl::init(MAIN_ENTRY_NAME), cl::cat(TypeScriptCompilerCategory)};

cl::opt<bool> dumpObjectFile{"dump-object-file", cl::Hidden, cl::desc("Write the object the JIT compiled to the file given by "
        "--object-filename (default: <input file>.o)"), cl::init(false), cl::cat(TypeScriptCompilerDebugCategory)};

cl::opt<std::string> objectFilename{"object-filename", cl::Hidden, cl::desc("The file --dump-object-file writes (default: <input file>.o)"), cl::cat(TypeScriptCompilerDebugCategory)};

cl::opt<bool> jitCache{"jit-cache", cl::desc("--emit=jit: compile the program and each .ts module it imports into an object of its own, kept in a cache folder and loaded from there while its sources do not change (on by default; --jit-cache=false compiles everything into one module every run)"), cl::init(true), cl::cat(TypeScriptCompilerCategory)};
cl::opt<bool> jitNative{"jit-native", cl::desc("--emit=jit on Windows: link the JIT cache's objects into a DLL with a PDB and load it with the system loader, so that WinDbg and Visual Studio can debug the program with its symbols and source (implies --di unless --opt is given; needs a linker and the JIT cache)"), cl::cat(TypeScriptCompilerCategory)};
cl::opt<bool> wholeProgram{"whole-program", cl::desc("Take the modules compiled as the whole program, and leave out of each class's vtable the methods no call names, so that they and what they call are not linked (the default for --emit=exe built from source; --whole-program=false keeps them; with --emit=llvm or obj, only for a file that imports no .ts module)"), cl::cat(TypeScriptCompilerCategory)};
cl::opt<std::string> jitCacheDir{"jit-cache-dir", cl::desc("--emit=jit: the folder the JIT cache keeps its objects in (default: '__jit' beside each source file)"), cl::value_desc("folder"), cl::cat(TypeScriptCompilerCategory)};

cl::opt<unsigned> jitJobs{"jit-jobs", cl::desc("--emit=jit: how many files of the program the JIT cache compiles at the same time (default: the number of hardware threads)"), cl::value_desc("n"), cl::init(0), cl::cat(TypeScriptCompilerCategory)};

cl::opt<unsigned> jobs{"jobs", cl::desc("--emit=exe: how many modules of the program are compiled at the same time (default: the number of hardware threads; 1: one after another). The result is the same. Not with -mm=own, --obj or modules that import each other, which are compiled one after another"), cl::value_desc("n"), cl::init(0), cl::cat(TypeScriptCompilerBuildCategory)};
// For tests: the objects are written there, and stay
cl::opt<std::string> keepObjects{"keep-objects", cl::Hidden, cl::desc("--emit=exe: the folder to write each module's object to, as <place>_<file name>.obj (.o), and leave it in; the program's place is after its imports"), cl::value_desc("folder"), cl::cat(TypeScriptCompilerBuildCategory)};

cl::opt<bool> verbose{"verbose", cl::desc("Verbose output: print the linker's command line and what else is run"), cl::init(false), cl::cat(TypeScriptCompilerDebugCategory)};
// the linker's own failure message says "use -v to see invocation" (TSLANG_ISSUES 36)
cl::alias verboseShort{"v", cl::desc("Alias for --verbose"), cl::aliasopt(verbose)};
cl::opt<bool> printOp{"print-op", cl::Hidden, cl::desc("Print the operation with each diagnostic"), cl::init(false), cl::cat(TypeScriptCompilerDebugCategory)};
cl::opt<bool> printStackTrace{"print-stack-trace", cl::Hidden, cl::desc("Print a stack trace with each diagnostic"), cl::init(false), cl::cat(TypeScriptCompilerDebugCategory)};

// cl::opt<std::string> targetTriple("mtriple", cl::desc("Override target triple for module"));

cl::opt<enum MemoryModel> memoryModelOpt("mm", cl::desc("Memory management of the compiled code"),
                                       cl::values(clEnumValN(MemoryModelGC, "gc", "garbage collection (default)")),
                                       cl::values(clEnumValN(MemoryModelRC, "rc", "reference counting, no collector (in development; cycles and anything the counts miss leak)")),
                                       cl::values(clEnumValN(MemoryModelNone, "none", "no reclamation, leak everything")),
                                       cl::values(clEnumValN(MemoryModelOwn, "own", "single ownership inferred at compile time, no counting (in development; ownership that cannot be proven is a compile error)")),
                                       cl::init(MemoryModelGC), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> atomicRCOpt("atomic-rc", cl::desc("-mm=rc: change reference counts with atomic operations, so objects can be shared between threads"), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> disableWarnings("nowarn", cl::desc("Disable warnings"), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> verifyOwnership("verify-ownership", cl::desc("Check that every slot taking a reference gives it back on every path out of the function, unwind paths included"), cl::cat(TypeScriptCompilerCategory));
cl::opt<OwnFallback> ownFallbackOpt("own-fallback", cl::desc("-mm=own: where inference cannot prove a move or a borrow, report an error (error) or keep rc's count for that object, with a warning (count); ignored under every other -mm"),
                                    cl::values(clEnumValN(OwnFallback::Error, "error", "report an error (default)")),
                                    cl::values(clEnumValN(OwnFallback::Count, "count", "keep rc's count for that object, with a warning")),
                                    cl::init(OwnFallback::Error), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> noStringAppendBuilder("no-string-append-builder", cl::desc("Keep every `s += x` a new string; by default an append to a local string goes in place, into spare room"), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> noStackPromotion("no-stack-promotion", cl::desc("Keep every allocation on the heap; by default one that provably never outlives its function goes on the stack"), cl::cat(TypeScriptCompilerCategory));
cl::opt<unsigned> stackPromotionMaxObject("stack-promotion-max-object", cl::desc("The most bytes one object may take on the stack"), cl::init(256), cl::cat(TypeScriptCompilerCategory));
cl::opt<unsigned> stackPromotionMaxFrame("stack-promotion-max-frame", cl::desc("The most bytes one function may put on the stack through promotion"), cl::init(4096), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> stackPromotionReport("stack-promotion-report", cl::desc("Report, for every allocation, whether it went on the stack and if not why"), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> ownReport("own-report", cl::desc("-mm=own: report every place that is counted, copied or made immortal without a warning"), cl::cat(TypeScriptCompilerCategory));
// Test-only: build a module as one built before borrow facts existed, which publishes none.
cl::opt<bool> noBorrowFactsExport("no-borrow-facts-export", cl::desc("Do not write the module's borrow facts (__tsborrow_) for importers"), cl::Hidden, cl::cat(TypeScriptCompilerCategory));
// Debugging and tests: what a program linked against the file would read.
cl::opt<std::string> printBorrowFacts("print-borrow-facts", cl::desc("Print the borrow facts (__tsborrow_ symbols) of an object file or static library, then exit"), cl::value_desc("file"), cl::Hidden, cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> ownSkipInference("own-skip-inference", cl::Hidden, cl::desc("Under -mm=own, skip ownership inference so the lowering backstop can be tested"), cl::cat(TypeScriptCompilerDebugCategory));
cl::opt<bool> generateDebugInfo("di", cl::desc("Generate debug information"), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> lldbDebugInfo("lldb", cl::desc("Generate debug information for LLDB"), cl::cat(TypeScriptCompilerCategory));
cl::list<std::string> exportFilters("export", cl::desc("Symbols to export, comma separated: 'all', 'none', names or globs (short or namespaced, e.g. 'add' or 'M.*') to export, '!name' to exclude. When no filter names what to export, the 'export' keyword decides. Useful to build a static and a shared library from the same code"),
                                       cl::value_desc("all|none|name|!name"), cl::ZeroOrMore, cl::MiscFlags::CommaSeparated,
                                       cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> embedExportDeclarationsAction("embed-declarations", cl::desc("Write the exported declarations beside the object or shared library (<name>.d.ts), where 'import' reads them (on by default)"), cl::init(true), cl::cat(TypeScriptCompilerCategory));

cl::opt<std::string> defaultlibpath("default-lib-path", cl::desc("Default library path: the folder that holds the subfolder '" DEFAULT_LIB_DIR "' (or DEFAULT_LIB_PATH environment variable)"), cl::value_desc("defaultlibpath"), cl::cat(TypeScriptCompilerBuildCategory));
cl::opt<std::string> gclibpath("gc-lib-path", cl::desc("GC library path: the folder with 'gc.lib' (or GC_LIB_PATH environment variable)"), cl::value_desc("gclibpath"), cl::cat(TypeScriptCompilerBuildCategory));
cl::opt<std::string> gcsharedlibpath("gc-shared-lib-path", cl::desc("Shared GC library path: the directory with gc.dll's import library 'gc.lib' (gc.dll beside it or in '../bin'). Used under -mm=gc for --emit=dll and for executables that import a shared library, so the process has one collector (or GC_SHARED_LIB_PATH environment variable; default: '<gc-lib-path>/gcdll')"), cl::value_desc("gcsharedlibpath"), cl::cat(TypeScriptCompilerBuildCategory));
cl::opt<std::string> llvmlibpath("llvm-lib-path", cl::desc("LLVM library path (or LLVM_LIB_PATH environment variable). Not needed any more: programs no longer link an LLVM library. Accepted so older scripts keep working"), cl::value_desc("llvmlibpath"), cl::cat(TypeScriptCompilerBuildCategory));
cl::opt<std::string> tslanglibpath("tslang-lib-path", cl::desc("tslang runtime library path: the folder with 'TypeScriptAsyncRuntime.lib' (or TSLANG_LIB_PATH environment variable)"), cl::value_desc("tslanglibpath"), cl::cat(TypeScriptCompilerBuildCategory));
cl::opt<std::string> emsdksysrootpath("emsdk-sysroot-path", cl::desc("Emscripten sysroot path: the folder '<...>/emsdk/upstream/emscripten/cache/sysroot' (or EMSDK_SYSROOT_PATH environment variable), used with --mtriple=wasm32-pc-emscripten"), cl::value_desc("emsdksysrootpath"), cl::cat(TypeScriptCompilerBuildCategory));
cl::opt<std::string> androidndkpath("android-ndk-path", cl::desc("Android NDK path: the folder that holds 'toolchains/llvm/prebuilt' (or ANDROID_NDK_HOME environment variable), used with --mtriple=<arch>-linux-android<api>"), cl::value_desc("androidndkpath"), cl::cat(TypeScriptCompilerBuildCategory));
cl::list<std::string> gpuArchs{"gpu-arch", cl::desc("GPUs gpuLaunch's kernels are compiled for, comma separated: sm_<n> (NVIDIA, e.g. sm_75), gfx<n> or gfx<n>-generic (AMD, e.g. gfx1100), intel (Intel, SPIR-V). Each goes into the program and the one a driver on the machine runs is used. Default: every GPU this tslang can compile for (or TSLANG_GPU_ARCH). See docs/gpu.md"), cl::ZeroOrMore, cl::MiscFlags::CommaSeparated, cl::cat(TypeScriptCompilerCategory)};
cl::list<std::string> libs{"lib", cl::desc("Libraries to link, comma separated"), cl::ZeroOrMore, cl::MiscFlags::CommaSeparated, cl::cat(TypeScriptCompilerBuildCategory)};
cl::list<std::string> objs{"obj", cl::desc("Object files to link, comma separated"), cl::ZeroOrMore, cl::MiscFlags::CommaSeparated, cl::cat(TypeScriptCompilerBuildCategory)};
// Windows, every memory model but gc: the heap a program allocates from. An executable links mimalloc
// (TypeScriptMimalloc.lib), and the JIT gives the program it runs mimalloc, unless the program loads a
// library tslang built - such a library allocates from the process heap, and so must the program.
cl::opt<bool> processHeap("process-heap", cl::desc("Windows: allocate from the process heap (HeapAlloc) instead of mimalloc, in an executable (--emit=exe) and under --emit=jit. For heap debugging tools such as page heap"), cl::init(false), cl::cat(TypeScriptCompilerBuildCategory));
cl::list<std::string> ownFacts{"own-facts", cl::desc("Objects (or static libraries) of the modules this one imports, compiled under -mm=own and linked with it: their ownership facts are trusted for calls into them (used with -mm=own)"), cl::ZeroOrMore, cl::MiscFlags::CommaSeparated, cl::cat(TypeScriptCompilerBuildCategory)};

cl::opt<bool> noDefaultLib("no-default-lib", cl::desc("Do not load the default library"), cl::init(false), cl::cat(TypeScriptCompilerCategory));
cl::opt<enum DefaultLibAdapters> defaultLibAdapters("default-lib-adapters", cl::desc("The functions that read an error held in a value of type 'any' by key: taken from the static default library, or generated in the program, which compiles slower"),
                                       cl::values(clEnumValN(DefaultLibAdaptersAuto, "auto", "taken with --emit=exe, generated otherwise (default)")),
                                       cl::values(clEnumValN(DefaultLibAdaptersOn, "on", "taken: the build links the static default library with the output. Not with --emit=jit or --emit=dll")),
                                       cl::values(clEnumValN(DefaultLibAdaptersOff, "off", "generated")),
                                       cl::init(DefaultLibAdaptersAuto), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> enableBuiltins("builtins", cl::desc("Built-in functions, needed when the default library is not used (on by default)"), cl::init(true), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> entryPoint("entry-point", cl::desc("This file holds the program's entry point, so give it a 'main' even when its root only declares and initializes variables. Implied by --emit=jit and --emit=exe; pass it for the program's own file when building with --emit=obj and linking yourself, and leave it off for the libraries linked beside it"), cl::init(false), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> appendGCtorsToMethod("gctors-as-method", cl::desc("Create a function (" MLIR_GCTORS ") that initializes static objects, instead of global constructors (gctors)"), cl::init(false), cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> strictNullChecks("strict-null-checks", cl::desc("Strict null checks, as tsc's \"strictNullChecks\" (on by default)"), cl::init(true), cl::cat(TypeScriptCompilerCategory));

// JSX (.tsx): an element is a call of the factory, as tsc's "jsx": "react" emits it (docs/jsx.md)
cl::opt<std::string> jsxMode("jsx", cl::desc("How JSX is compiled, as tsc's \"jsx\" option: react (the default), preserve and react-native are a call of the --jsx-factory; react-jsx and react-jsxdev (the automatic runtime) are not supported"), cl::init(""), cl::cat(TypeScriptCompilerCategory));
cl::opt<std::string> jsxFactory("jsx-factory", cl::desc("The function a JSX element calls, as tsc's \"jsxFactory\": a name or a dotted name (default h, the default library's). A file's /** @jsx name */ comment wins"), cl::init(""), cl::cat(TypeScriptCompilerCategory));
cl::opt<std::string> jsxFragmentFactory("jsx-fragment-factory", cl::desc("What a JSX fragment <>...</> passes as its tag, as tsc's \"jsxFragmentFactory\" (default Fragment, the default library's). A file's /** @jsxFrag name */ comment wins"), cl::init(""), cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> checkStringLength("check-string-length", cl::Hidden, cl::init(false), cl::desc("Stop the program when a string's stored length is not its text's (for testing the compiler and the library)"), cl::cat(TypeScriptCompilerDebugCategory));

cl::opt<std::string> sanitize("sanitize", cl::desc("Build the executable with a sanitizer: 'address' (AddressSanitizer: use after free, double free, "
                                                   "out-of-bounds reads and writes of the heap, the stack and globals). Linux executables (--emit=exe) only; "
                                                   "the clang resource directory with the sanitizer runtime is --clang-resource-dir, TSLANG_CLANG_RESOURCE_DIR, "
                                                   "the LLVM tslang was built with, or lib/clang/<version> beside tslang"),
                              cl::value_desc("address"), cl::init(""), cl::cat(TypeScriptCompilerBuildCategory));

cl::opt<std::string> clangResourceDir("clang-resource-dir", cl::desc("The clang resource directory (lib/clang/<version>) whose sanitizer runtime --sanitize links "
                                                                     "(or TSLANG_CLANG_RESOURCE_DIR)"),
                                      cl::value_desc("dir"), cl::init(""), cl::cat(TypeScriptCompilerBuildCategory));

cl::opt<bool> enableFastMath("fast-math", cl::desc("Allow aggressive floating-point optimizations (reassociation, reciprocal, FMA contraction, approximate math functions). "
                                                   "May change results of floating-point computations; NaN and Infinity semantics are preserved."), cl::init(false), cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> fastReductions("fast-reductions", cl::desc("Let a floating-point sum or product in a loop (`s += a[i]`) be added in another order, so the "
                                                         "loop is vectorized; its result may differ in the last bits from the order the program "
                                                         "wrote, between CPUs, and between --emit=jit and an executable. Nothing else changes (see --fast-math)"),
                             cl::init(false), cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> checkReads("check-reads", cl::desc("Throw a RangeError where an array element is read past the array's end or at a negative index "
                                                 "(`a[a.length]`); by default such a read is not checked and gives what the memory there holds"),
                         cl::init(false), cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> noAliasTags("no-alias-tags", cl::desc("Emit no alias information (TBAA) for array headers, array elements, class fields and "
                                                   "Shared values; by default an optimized build has it, so loops over arrays can be vectorized"),
                          cl::init(false), cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> noLoopSplitting("no-loop-splitting", cl::desc("Do not split array loops before the vectorizer (a copy of a loop for an "
                                                           "array long enough on entry, for a `number` bound that fits an integer, "
                                                           "and for a typed array's window); by default an optimized build does"),
                              cl::init(false), cl::cat(TypeScriptCompilerCategory));

cl::opt<bool> newVSCodeFolder("new", cl::desc("Create a new VS Code project"), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> newCMakeFolder("cmake", cl::desc("Create a new CMake project"), cl::cat(TypeScriptCompilerCategory));
cl::opt<bool> installDefaultLibCmd("install-default-lib", cl::desc("Install the default library, into the folder given by --default-lib-path"), cl::cat(TypeScriptCompilerCategory));

// What a build script stages into and a CMake project links from, so neither has to spell out the
// layout (see getDefaultLibSubDir): the subfolder of --default-lib-path for -mtriple, --di and -mm.
enum DefaultLibKind
{
    DefaultLibKindNotAsked,
    DefaultLibKindStatic,
    DefaultLibKindShared
};
cl::opt<enum DefaultLibKind> printDefaultLibDir("print-default-lib-dir", cl::desc("Print the folder, relative to --default-lib-path, holding the default library built for -mtriple (default: the host), --di (debug, else release) and -mm, then exit"),
                                       cl::values(clEnumValN(DefaultLibKindStatic, "lib", "the static library")),
                                       cl::values(clEnumValN(DefaultLibKindShared, "dll", "the shared library")),
                                       cl::init(DefaultLibKindNotAsked), cl::cat(TypeScriptCompilerBuildCategory));

static void TslangPrintVersion(llvm::raw_ostream &OS) {
  OS << "TypeScript Compiler (https://github.com/ASDAlexander77/TypeScriptCompiler):" << '\n';

  llvm::StringRef packageVersion = TSLANG_PACKAGE_VERSION;
  if (packageVersion.empty() || packageVersion == "0.0.0-not-set")
  {
    OS << "  tslang version (commit " << TSLANG_GIT_COMMIT_HASH << ")" << '\n' << '\n';
  }
  else
  {
    OS << "  tslang version " << packageVersion << '\n' << '\n';
  }

  cl::PrintVersionMessage();
}

void HideUnrelatedOptionsButVisibleForHidden(cl::SubCommand &Sub) {
    for (auto &I : Sub.OptionsMap) {
        if (I.second->getOptionHiddenFlag() == cl::ReallyHidden)
            I.second->setHiddenFlag(cl::Hidden/*cl::ReallyHidden*/);
    }
}

std::string GetTemporaryPath(llvm::StringRef Prefix, llvm::StringRef Suffix)
{
    llvm::SmallString<256> Path;
    auto EC = llvm::sys::fs::createTemporaryFile(Prefix, Suffix, Path);
    if (EC)
    {
        return "";
    }

    return std::string(Path.str());
}

std::string mergeWithDefaultLibPath(std::string defaultlibpath, std::string subPath)
{
    if (defaultlibpath.empty())
    {
        return subPath;
    }

    llvm::SmallVector<char> path(0);
    llvm::SmallVector<char> nativePath(0);
    llvm::sys::path::append(path, defaultlibpath, subPath);
    llvm::sys::path::native(path, nativePath);    
    llvm::StringRef str(nativePath.data(), nativePath.size());
    return str.str();
}

std::string makeAbsolutePath(std::string subPath)
{
    if (subPath.empty())
    {
        return "";
    }

    if (!llvm::sys::fs::exists(subPath))
    {
        return "";
    }

    llvm::SmallVector<char> path(0);
    llvm::SmallVector<char> nativePath(0);
    llvm::sys::path::append(path, subPath);
    llvm::sys::fs::make_absolute(path);
    llvm::sys::path::native(path, nativePath);    
    llvm::StringRef str(nativePath.data(), nativePath.size());

    if (!llvm::sys::fs::exists(str))
    {
        return "";
    }

    return str.str();
}

bool prepareDefaultLib(CompileOptions &compileOptions)
{
    if (noDefaultLib)
    {
        return true;
    }

    // TODO: temp hack
    auto defaultLibPathVariable = getDefaultLibPath();
    auto fullPath = mergeWithDefaultLibPath(defaultLibPathVariable, DEFAULT_LIB_DIR "/");
    auto isDir = llvm::sys::fs::is_directory(fullPath);
    if (!defaultLibPathVariable.empty() && !isDir) 
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "Default lib path: " << fullPath
                                    << " does not exist or is not a directory\n";
        return false;
    }

    compileOptions.noDefaultLib |= !isDir;
    if (!compileOptions.noDefaultLib)
    {
        compileOptions.defaultDeclarationTSFile = mergeWithDefaultLibPath(getDefaultLibPath(), DEFAULT_LIB_DIR "/lib.d.ts");
    }

    return true;
}

#if _MSC_VER && _DEBUG
// The leak report at exit (_CRTDBG_LEAK_CHECK_DF below) goes out as _CRT_WARN. Building an exe or
// dll runs llvm::InitLLVM (exe.cpp), which installs LLVM's AvoidMessageBoxHook: it answers every CRT
// report with "retry", and a retry makes the report macro call _CrtDbgBreak - so a debug tslang ended
// every --emit=exe/dll with an unhandled breakpoint (0x80000003) after writing its output. Hooks
// installed with _CrtSetReportHook2 run before that one: a warning is written where it would have
// gone anyway (the debugger output) and never asks to break. Asserts and errors still reach LLVM's hook.
static int ReportWarningWithoutBreak(int reportType, char *message, int *returnValue)
{
    if (reportType != _CRT_WARN)
    {
        return FALSE;
    }

    if (message)
    {
        OutputDebugStringA(message);
    }

    if (returnValue)
    {
        *returnValue = 0;
    }

    return TRUE;
}
#endif

// A context with every dialect the compiler generates and lowers through loaded.
std::unique_ptr<mlir::MLIRContext> createMLIRContext()
{
    mlir::DialectRegistry registry;
    // Only the extensions of the dialects the compiler loads (below). registerAllExtensions would
    // reference every upstream dialect's extension (GPU, NVVM, ROCDL, linalg, vector, sparse
    // tensor, the transform dialect's...) and keep ~13 MB of code nothing runs in the executable.
    mlir::arith::registerConvertArithToLLVMInterface(registry);
    mlir::cf::registerConvertControlFlowToLLVMInterface(registry);
    mlir::func::registerAllExtensions(registry);
    mlir::registerConvertFuncToLLVMInterface(registry);
    mlir::index::registerConvertIndexToLLVMInterface(registry);
    mlir::registerConvertMathToLLVMInterface(registry);
    // the llvm dialect promises an inliner interface that only registerAllDialects provides: without
    // it a pass that inlines past lowering (the JIT's) failed the promise check in an assertions build
    mlir::LLVM::registerInlinerInterface(registry);

    auto mlirContext = std::make_unique<mlir::MLIRContext>(registry);
    // Load our Dialect in this MLIR Context.
    mlirContext->getOrLoadDialect<mlir::typescript::TypeScriptDialect>();
    mlirContext->getOrLoadDialect<mlir::arith::ArithDialect>();
    mlirContext->getOrLoadDialect<mlir::math::MathDialect>();
    mlirContext->getOrLoadDialect<mlir::index::IndexDialect>();
    mlirContext->getOrLoadDialect<mlir::cf::ControlFlowDialect>();
    mlirContext->getOrLoadDialect<mlir::func::FuncDialect>();
    mlirContext->getOrLoadDialect<mlir::DLTIDialect>();
    mlirContext->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
#ifdef ENABLE_ASYNC
    mlirContext->getOrLoadDialect<mlir::async::AsyncDialect>();
#endif

    mlirContext->printOpOnDiagnostic(printOp.getValue());
    mlirContext->printStackTraceOnDiagnostic(printStackTrace.getValue());
    return mlirContext;
}

// The backends tslang links (TSLANG_TARGETS in CMakeLists.txt). Not llvm::InitializeAllTargets():
// it calls into every backend LLVM was built with, which would link them all.
#define TSLANG_INITIALIZE_TARGET(T)                                                                \
    LLVMInitialize##T##TargetInfo();                                                               \
    LLVMInitialize##T##Target();                                                                   \
    LLVMInitialize##T##TargetMC();                                                                 \
    LLVMInitialize##T##AsmPrinter();                                                               \
    LLVMInitialize##T##AsmParser();

#ifdef TSLANG_TARGET_AMDGPU
// declared here: an LLVM whose llvm/Config/Targets.def predates the AMDGPU libraries added to it does not
// declare them
extern "C" void LLVMInitializeAMDGPUTargetInfo();
extern "C" void LLVMInitializeAMDGPUTarget();
extern "C" void LLVMInitializeAMDGPUTargetMC();
extern "C" void LLVMInitializeAMDGPUAsmPrinter();
#endif
#ifdef TSLANG_TARGET_SPIRV
// as AMDGPU's above
extern "C" void LLVMInitializeSPIRVTargetInfo();
extern "C" void LLVMInitializeSPIRVTarget();
extern "C" void LLVMInitializeSPIRVTargetMC();
extern "C" void LLVMInitializeSPIRVAsmPrinter();
#endif

static void initializeTargets()
{
#ifdef TSLANG_TARGET_X86
    TSLANG_INITIALIZE_TARGET(X86)
#endif
#ifdef TSLANG_TARGET_ARM
    TSLANG_INITIALIZE_TARGET(ARM)
#endif
#ifdef TSLANG_TARGET_AARCH64
    TSLANG_INITIALIZE_TARGET(AArch64)
#endif
#ifdef TSLANG_TARGET_WEBASSEMBLY
    TSLANG_INITIALIZE_TARGET(WebAssembly)
#endif
#ifdef TSLANG_TARGET_NVPTX
    // no AsmParser: PTX is only emitted (gpu.cpp)
    LLVMInitializeNVPTXTargetInfo();
    LLVMInitializeNVPTXTarget();
    LLVMInitializeNVPTXTargetMC();
    LLVMInitializeNVPTXAsmPrinter();
#endif
#ifdef TSLANG_TARGET_AMDGPU
    // AMD GPU code objects (gpu.cpp); no AsmParser needed either
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
#endif
#ifdef TSLANG_TARGET_SPIRV
    // Intel GPU SPIR-V (gpu.cpp)
    LLVMInitializeSPIRVTargetInfo();
    LLVMInitializeSPIRVTarget();
    LLVMInitializeSPIRVTargetMC();
    LLVMInitializeSPIRVAsmPrinter();
#endif
}

#undef TSLANG_INITIALIZE_TARGET

int generateModule(GeneratedImport &entry, CompileOptions options, const std::vector<std::string> &classesReadByName)
{
    entry.module = nullptr;
    entry.options = std::move(options);
    entry.options.classesReadByName = classesReadByName;
    auto disableWarnings = entry.options.disableWarnings;
    // (its warnings are said already)
    entry.options.disableWarnings = disableWarnings || !classesReadByName.empty();
    entry.context = createMLIRContext();
    if (!entry.contextThreads)
    {
        entry.context->disableMultithreading();
    }

    entry.sourceMgr = std::make_unique<llvm::SourceMgr>();
    auto generationTiming = compileTiming().nest("MLIR generation");
    auto error = compileTypeScriptFileIntoMLIR(*entry.context, entry.import, *entry.sourceMgr, entry.module, entry.options);
    entry.options.disableWarnings = disableWarnings;
    return error;
}

int generateImportedModule(GeneratedImport &entry, const CompileOptions &baseOptions,
                           const std::vector<std::string> &classesReadByName)
{
    auto options = baseOptions;
    options.generateEntryPoint = false;
    options.compiledAsImport = true;
    options.sourceImports.clear();
    options.sharedLibraryImports.clear();
    return generateModule(entry, std::move(options), classesReadByName);
}

// The module's name in its .dwo file's: of two of one name, in two folders, the later one's is numbered
static std::string dwoModuleNameOf(const std::string &import, const std::vector<std::string> &imports)
{
    auto stem = llvm::sys::path::stem(import);
    auto name = stem.str();
    auto same = 0;
    for (auto &other : imports)
    {
        if (other == import)
        {
            break;
        }

        // (files whose names differ in case only are one on Windows and macOS)
        if (llvm::sys::path::stem(other).equals_insensitive(stem))
        {
            same++;
        }
    }

    return same ? name + "." + std::to_string(same + 1) : name;
}

// The module is linked from an object given with --obj, of its name
static bool givenAsObject(llvm::StringRef import)
{
    auto stem = llvm::sys::path::stem(import);
    return llvm::any_of(objs, [&](const std::string &obj) { return llvm::sys::path::stem(obj) == stem; });
}

// Where the top-level code of a module compiled with the program runs: after that of the modules it imports and before
// the program's (#1543). `imports`: the program's, each after those it imports.
//
// An object given has its place already, IMPORTER_OBJECT_CONSTRUCTOR_ORDER and its import depth, or before that when it
// imports none. What it imports has to run before it, and what imports it after (#2649).
static int constructorOrderOf(const GeneratedImport &entry, const std::vector<std::string> &imports)
{
    auto place = static_cast<int>(llvm::find(imports, entry.import) - imports.begin());
    auto inOrder = [&](int first, int end) { return (std::min)(first + place, end - 1); };

    // one of another name: which module it is is not known yet (finishImportedModules)
    auto givenByAnotherName = llvm::any_of(objs, [&](const std::string &obj) {
        auto stem = llvm::sys::path::stem(obj);
        return llvm::none_of(imports, [&](const std::string &import) { return llvm::sys::path::stem(import) == stem; }) &&
               !readObjectDeclarations(obj).empty();
    });
    auto givenAfter = llvm::any_of(llvm::drop_begin(imports, (std::min)(static_cast<size_t>(place), imports.size())),
                                   [](const std::string &import) { return givenAsObject(import); });
    if (!givenByAnotherName && !givenAfter)
    {
        return inOrder(FIRST_IMPORT_CONSTRUCTOR_ORDER, PROGRAM_CONSTRUCTOR_ORDER);
    }

    // it may import one given: at its own depth, as if it were an object too
    if (givenByAnotherName || llvm::any_of(entry.options.sourceImports, [](const std::string &import) { return givenAsObject(import); }))
    {
        return (std::min)(IMPORTER_OBJECT_CONSTRUCTOR_ORDER + entry.options.importDepth, FIRST_IMPORT_CONSTRUCTOR_ORDER - 1);
    }

    return inOrder(FIRST_IMPORT_BEFORE_OBJECT_CONSTRUCTOR_ORDER, IMPORTER_OBJECT_CONSTRUCTOR_ORDER);
}

// --emit=exe and dll: the .ts modules the program imports (GitHub #1144), each compiled into an object of its own
// and linked with the program, whose object only declares what they define. Each is compiled as --emit=obj
// compiles a module linked beside the program (the JIT cache compiles them so too): no entry point, its top level
// run from its global constructors, what it imports declared only - in `imports`, the order generation found
// them, each after those it imports. A module already given as an object (`--obj=`, of its name or with its
// declarations beside it) is not linked again; a DLL declares what its modules export as well as its own.
//
// `importDeclarations` gets their declarations, for the program's (once its object is written: writing it sets them).
// Two steps, so that a program build under own sees every module before any is compiled (plan
// own-whole-program-facts Task 3): generateImportedModules, then finishImportedModules.
static int generateImportedModules(const std::vector<std::string> &imports, const CompileOptions &baseOptions,
                                   std::vector<std::unique_ptr<GeneratedImport>> &generated)
{
    for (auto &import : imports)
    {
        if (givenAsObject(import))
        {
            continue;
        }

        // (where generation left it: what it set up may hold the options' or the source manager's address)
        generated.push_back(std::make_unique<GeneratedImport>());
        auto &entry = *generated.back();
        entry.import = import;
        if (auto error = generateImportedModule(entry, baseOptions))
        {
            return error;
        }
    }

    return 0;
}

// The modules of a program with a class another of them reads by name through a base of it, generated again so that the
// class has its keys (classesReadElsewhere, #2624). `module` is the program's own.
static int generateReadElsewhere(mlir::OwningOpRef<mlir::ModuleOp> &module,
                                 std::vector<std::unique_ptr<GeneratedImport>> &generated, GenerateAgain generateAgain)
{
    // the program's first, then each import's
    std::vector<mlir::typescript::ModuleClassReads> reads;
    std::vector<std::vector<std::string>> given(generated.size() + 1);
    reads.push_back(mlir::typescript::collectModuleClassReads(*module));
    for (auto &entry : generated)
    {
        reads.push_back(mlir::typescript::collectModuleClassReads(*entry->module));
    }

    while (true)
    {
        std::vector<const mlir::typescript::ModuleClassReads *> modules;
        for (auto &entry : reads)
        {
            modules.push_back(&entry);
        }

        llvm::SmallVector<size_t> again;
        for (auto [index, classes] : llvm::enumerate(mlir::typescript::classesReadElsewhere(modules)))
        {
            // (each class is given once: it is then one its module reads)
            auto count = given[index].size();
            for (auto &name : classes)
            {
                if (!llvm::is_contained(given[index], name))
                {
                    given[index].push_back(name);
                }
            }

            if (given[index].size() != count)
            {
                again.push_back(index);
            }
        }

        if (again.empty())
        {
            return 0;
        }

        if (auto error = generateAgain(again, given))
        {
            return error;
        }

        for (auto index : again)
        {
            reads[index] = mlir::typescript::collectModuleClassReads(index == 0 ? *module : *generated[index - 1]->module);
        }
    }
}

// Read before the passes lower it away: a program that loads a tslang shared library has to
// share that library's garbage collector, so linking needs to know. See exe.cpp.
// Not a library `@dllimport("name")` names on a function: it is not one of tslang's, and shares nothing.
void findSharedLibraries(mlir::ModuleOp module, CompileOptions &compileOptions)
{
    module.walk([&](mlir::typescript::LoadLibraryPermanentlyOp op) {
        if (!op.getNative())
        {
            compileOptions.importsSharedLibrary = true;
        }
    });
}

// #1339: an executable built from source alone is the whole program, and a method no call of any of its modules
// names leaves its class's vtable (planUnreadVirtualSlotsOfProgram). Not with an object given (`--obj`: its calls are not
// seen), nor a shared library loaded (its code may call the program's classes). A C library (`--lib`) reaches no
// class of the program but through one of its own, which a class of the program then extends (and is kept). An
// IR or object dump is one module of a program unknown: only with --whole-program, and only a file importing no
// .ts module.
static bool erasesUnreadSlots(const CompileOptions &compileOptions)
{
    auto programBuild = emitAction == Action::BuildExe && objs.empty() && compileOptions.sharedLibraryImports.empty() &&
                        !compileOptions.importsSharedLibrary && !compileOptions.importCycle;
    auto singleModuleDump = (emitAction == Action::DumpLLVMIR || emitAction == Action::DumpByteCode ||
                             emitAction == Action::DumpObj || emitAction == Action::DumpAssembly) &&
                            objs.empty() && compileOptions.sourceImports.empty() &&
                            compileOptions.sharedLibraryImports.empty() && !compileOptions.importsSharedLibrary;
    return wholeProgram.getNumOccurrences() > 0 ? wholeProgram && (programBuild || singleModuleDump) : programBuild;
}

// A program whose modules may read each other's classes by name (generateReadElsewhere): not under own, which
// refuses to read by a key known at run time
static bool readsClassesOfModules(const CompileOptions &compileOptions)
{
    return emitAction == Action::BuildExe && compileOptions.memoryModel != MemoryModelOwn &&
           !compileOptions.sourceImports.empty() && !compileOptions.importCycle;
}

int runProgramSteps(mlir::OwningOpRef<mlir::ModuleOp> &module, CompileOptions &compileOptions,
                    std::vector<std::unique_ptr<GeneratedImport>> &generated, GenerateAgain generateAgain)
{
    // (before the program's is generated again)
    auto eraseUnreadSlots = erasesUnreadSlots(compileOptions);
    auto importsAcyclic = llvm::none_of(generated, [](auto &entry) { return entry->options.importCycle; });
    if (readsClassesOfModules(compileOptions) && importsAcyclic)
    {
        if (auto error = generateReadElsewhere(module, generated, generateAgain))
        {
            return error;
        }
    }

    // the functions each module has to keep for the others (not with an object given: what it uses is not seen)
    if (emitAction == Action::BuildExe && importsAcyclic && !compileOptions.importCycle && objs.empty() && !generated.empty())
    {
        auto usedOutside = std::make_shared<llvm::StringSet<>>();
        mlir::typescript::collectFunctionsUsedOutside(*module, *usedOutside);
        for (auto &entry : generated)
        {
            mlir::typescript::collectFunctionsUsedOutside(*entry->module, *usedOutside);
        }

        compileOptions.functionsUsedOutside = usedOutside;
        for (auto &entry : generated)
        {
            entry->options.functionsUsedOutside = usedOutside;
        }
    }

    // #1339: the facts of every module first, then the slots made null in each by them all
    if (eraseUnreadSlots && importsAcyclic)
    {
        llvm::SmallVector<mlir::ModuleOp> modules{*module};
        for (auto &entry : generated)
        {
            modules.push_back(*entry->module);
        }

        mlir::typescript::planUnreadVirtualSlotsOfProgram(modules);
    }

    return 0;
}

// Where the object of a module is written: in the temporary folder, or by --keep-objects
static std::string moduleObjectPath(llvm::StringRef name, size_t place)
{
    auto extension = getDefaultExt(Action::DumpObj);
    if (keepObjects.empty())
    {
        return GetTemporaryPath(name, extension);
    }

    // (one that cannot be made is said when the object is opened)
    llvm::sys::fs::create_directories(keepObjects);
    llvm::SmallString<256> path(keepObjects);
    llvm::sys::path::append(path, llvm::Twine(place) + "_" + name + "." + extension);
    return path.str().str();
}

void removeModuleObject(llvm::StringRef object)
{
    if (keepObjects.empty() && !object.empty())
    {
        llvm::sys::fs::remove(object);
    }
}

bool programNeedsObjects(const CompileOptions &compileOptions)
{
    return compileOptions.generateDebugInfo &&
           llvm::Triple(compileOptions.moduleTargetTriple).isOSBinFormatMachO();
}

// `name` and `place`: its object's (moduleObjectPath)
static int finishModule(int argc, char **argv, GeneratedImport &entry, int constructorOrder, llvm::StringRef name,
                        size_t place, FinishedModule &finished)
{
    auto &options = entry.options;
    if (auto error = runMLIRPasses(*entry.context, *entry.sourceMgr, entry.module, options))
    {
        return error;
    }

    options.constructorOrder = constructorOrder;
    auto objectFile = moduleObjectPath(name, place);
    // (the file is made already, empty: a failure before the object is opened would leave it)
    llvm::FileRemover removeObject(objectFile);
    if (auto error = dumpObjOrAssembly(argc, argv, Action::DumpObj, objectFile, *entry.module, options))
    {
        return error;
    }

    // written: its module and context go now, not when every import is done
    entry.module = nullptr;
    entry.context.reset();

    removeObject.releaseFile();
    finished = {objectFile, options.libraryDeclarations};
    return 0;
}

int finishImportedModule(int argc, char **argv, GeneratedImport &entry, const std::vector<std::string> &imports,
                         FinishedModule &finished)
{
    entry.options.dwoModuleName = dwoModuleNameOf(entry.import, imports);
    size_t place = llvm::find(imports, entry.import) - imports.begin();
    return finishModule(argc, argv, entry, constructorOrderOf(entry, imports), llvm::sys::path::stem(entry.import), place,
                        finished);
}

// (the name its object has)
static std::string programObjectName()
{
    return llvm::sys::path::stem(getDefaultOutputFileName(Action::DumpObj)).str();
}

int finishProgramModule(int argc, char **argv, GeneratedImport &entry, size_t imports, FinishedModule &finished)
{
    return finishModule(argc, argv, entry, PROGRAM_CONSTRUCTOR_ORDER, programObjectName(), imports, finished);
}

// `imports`: the program's, those of `generated` among them. `ownFacts`, when given: the own facts of each import,
// compiled before, put on each later one and returned for the program's module (plan own-whole-program-facts Task 2).
static int finishImportedModules(int argc, char **argv, std::vector<std::unique_ptr<GeneratedImport>> &generated,
                                 const std::vector<std::string> &imports,
                                 std::string &importDeclarations, std::vector<std::string> &importObjects,
                                 std::string *ownFacts = nullptr)
{
    std::vector<std::string> ownFactsFiles;
    for (auto &entryPtr : generated)
    {
        auto &entry = *entryPtr;
        auto &options = entry.options;
        if (ownFacts && !ownFacts->empty())
        {
            options.importedOwnFacts += *ownFacts;
            typescript::addImportedOwnFactsToModule(*entry.module, options.importedOwnFacts);
        }

        FinishedModule finished;
        if (auto error = finishImportedModule(argc, argv, entry, imports, finished))
        {
            return error;
        }

        // ...nor one given as an object of another name: its declarations, written beside it by --emit=obj, are
        // the module's (own_facts246_lib.ts as own_facts246_gclib.obj)
        if (!finished.declarations.empty() &&
            llvm::any_of(objs, [&](const std::string &obj) { return readObjectDeclarations(obj) == finished.declarations; }))
        {
            llvm::sys::fs::remove(finished.object);
            continue;
        }

        importObjects.push_back(finished.object);
        importDeclarations += finished.declarations;
        if (ownFacts)
        {
            addOwnFactsOfObject(*ownFacts, ownFactsFiles, finished.object);
        }
    }

    return 0;
}

static int compileImportedModules(int argc, char **argv, const std::vector<std::string> &imports,
                                  const CompileOptions &baseOptions, std::string &importDeclarations,
                                  std::vector<std::string> &importObjects)
{
    // one at a time, as before: each module's context is let go before the next is generated
    for (auto &import : imports)
    {
        std::vector<std::unique_ptr<GeneratedImport>> generated;
        if (auto error = generateImportedModules({import}, baseOptions, generated))
        {
            return error;
        }

        if (auto error = finishImportedModules(argc, argv, generated, imports, importDeclarations, importObjects))
        {
            return error;
        }
    }

    return 0;
}

int main(int argc, char **argv)
{
#if _MSC_VER && _DEBUG
    _CrtSetReportHook2(_CRT_RPTHOOK_INSTALL, ReportWarningWithoutBreak);

    // Get current flag
    int tmpFlag = _CrtSetDbgFlag( _CRTDBG_REPORT_FLAG );
    tmpFlag |= _CRTDBG_LEAK_CHECK_DF;
    // Set flag to the new value.
    _CrtSetDbgFlag( tmpFlag );
    //_CrtSetReportMode(_CRT_WARN, _CRTDBG_MODE_DEBUG);
    // _CrtSetReportFile alone has no effect unless the report mode for that
    // category actually includes _CRTDBG_MODE_FILE - without this call the
    // default mode (_CRTDBG_MODE_WNDW) still pops the blocking "Assertion
    // failed" MessageBox on every assert(), which just looks like a hang in
    // a non-interactive/headless run.
    _CrtSetReportMode( _CRT_ASSERT, _CRTDBG_MODE_FILE );
    _CrtSetReportFile( _CRT_ASSERT, _CRTDBG_FILE_STDERR );
#endif

#ifdef _MSC_VER
    // `argv` is in the ANSI code page: a file name outside it (`①Ⅻㄨ.ts`) arrived as '?'s and could not be
    // opened. Read the command line as UTF-8, which LLVM's file functions take (what llvm::InitLLVM does).
    llvm::BumpPtrAllocator utf8ArgsAllocator;
    llvm::SmallVector<const char *> utf8Args;
    if (!llvm::sys::windows::GetCommandLineArguments(utf8Args, utf8ArgsAllocator))
    {
        argc = static_cast<int>(utf8Args.size());
        utf8Args.push_back(nullptr);
        argv = const_cast<char **>(utf8Args.data());
    }

    // Neither the CRT nor Windows may stop and ask. A modal dialog in an unattended run is not
    // a failure but a hang - whatever raised it waits forever on a window nobody is there to
    // close - and the compiler is run unattended far more often than not. `_CrtSetReportMode`
    // above only covers the debug CRT, so the release build needs `_set_error_mode` to send a
    // runtime error report to stderr; `SetErrorMode` is the same thought one layer out, for a
    // program that faults rather than reports: die, and let the caller see the exit code.
    // (The JIT'd program's own `assert` is handled separately, in jit.cpp.)
    _set_error_mode(_OUT_TO_STDERR);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif

    // A compiler crash (an access violation, a stack overflow, a failed assert) prints its stack
    // to stderr instead of ending with nothing but an exit code.
    llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);

    // version printer
    cl::SetVersionPrinter(TslangPrintVersion);

    // Register any command line options.
    mlir::registerAsmPrinterCLOptions();
    mlir::registerMLIRContextCLOptions();
    mlir::registerPassManagerCLOptions();
    mlir::registerDefaultTimingManagerCLOptions();
    mlir::tracing::DebugCounter::registerCLOptions();

    // Register for Obj/ASM
    // Initialize targets first, so that --version shows registered targets.
    initializeTargets();

    // Initialize codegen and IR passes used by llc so that the -print-after,
    // -print-before, and -stop-after options work.
    llvm::PassRegistry *Registry = llvm::PassRegistry::getPassRegistry();
    llvm::initializeCore(*Registry);
    llvm::initializeCodeGen(*Registry);
    llvm::initializeLoopStrengthReducePass(*Registry);
    llvm::initializeLowerIntrinsicsPass(*Registry);
    llvm::initializeUnreachableBlockElimLegacyPassPass(*Registry);
    llvm::initializeConstantHoistingLegacyPassPass(*Registry);
    llvm::initializeScalarOpts(*Registry);
    llvm::initializeVectorization(*Registry);
    llvm::initializeScalarizeMaskedMemIntrinLegacyPassPass(*Registry);
    llvm::initializeExpandReductionsPass(*Registry);
    llvm::initializeHardwareLoopsLegacyPass(*Registry);
    llvm::initializeTransformUtils(*Registry);
    llvm::initializeReplaceWithVeclibLegacyPass(*Registry);

    // Initialize debugging passes.
    llvm::initializeScavengerTestPass(*Registry);
    
    // End - Register for Obj/ASM

    cl::HideUnrelatedOptions({&TypeScriptCompilerCategory, &TypeScriptCompilerDebugCategory, &TypeScriptCompilerBuildCategory, &ObjOrAssemblyCategory});
    HideUnrelatedOptionsButVisibleForHidden(cl::SubCommand::getTopLevel());

    // --mcpu and --mattr are LLVM's own options and were hidden with the rest of them: shown, with what they are
    // for here (#2551)
    {
        auto &registered = cl::getRegisteredOptions();
        if (auto found = registered.find("mcpu"); found != registered.end())
        {
            found->second->setHiddenFlag(cl::NotHidden);
            found->second->addCategory(TypeScriptCompilerCategory);
            found->second->setDescription(
                "The CPU to compile for: x86-64 (the default: any 64-bit x86), x86-64-v2, x86-64-v3 (AVX2, 2013 "
                "and later), x86-64-v4, native (this machine's), or a CPU's name (--mcpu=help). A newer one lets "
                "loops use wider vectors and instructions such as popcnt and roundpd; the program then runs only "
                "on such CPUs. --emit=jit compiles for this machine's CPU by default");
        }

        if (auto found = registered.find("mattr"); found != registered.end())
        {
            found->second->setHiddenFlag(cl::NotHidden);
            found->second->addCategory(TypeScriptCompilerCategory);
            found->second->setDescription("CPU features to add or leave out, beside --mcpu: +avx2,+popcnt,-sse4.1 "
                                          "(--mattr=help)");
        }
    }

    // Register the Target and CPU printer for --version.
    cl::AddExtraVersionPrinter(llvm::sys::printDefaultTargetAndDetectedCPU);
    // Register the target printer for --version.
    cl::AddExtraVersionPrinter(llvm::TargetRegistry::printRegisteredTargetsForVersion);

    cl::ParseCommandLineOptions(argc, argv, "TypeScript native compiler\n");
    userSharedLibraries = clSharedLibs.size();

    // tsconfig.json (-p, or ./tsconfig.json without an input file) sets what the command line did
    // not, before anything below reads an option - see project.cpp
    auto compilesInput = !newVSCodeFolder && !newCMakeFolder && !installDefaultLibCmd && printBorrowFacts.empty()
                         && printDefaultLibDir == DefaultLibKindNotAsked;
    if (auto error = applyProjectConfig(compilesInput))
    {
        return error;
    }

    // only `rc` keeps counts for the flag to make atomic
    if (atomicRCOpt && memoryModelOpt != MemoryModelRC)
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "--atomic-rc needs -mm=rc\n";
        return -1;
    }

    // --sanitize: the one sanitizer there is, for an executable: the JIT runs in tslang's own process, which has
    // no sanitizer runtime, and a library leaves the runtime to the program that loads it
    if (!sanitize.empty())
    {
        if (sanitize != "address")
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "--sanitize takes 'address', got '" << sanitize << "'\n";
            return -1;
        }

        if (emitAction != Action::BuildExe)
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "--sanitize=address builds an executable: use it with --emit=exe\n";
            return -1;
        }
    }

    // neither links the static default library: the JIT loads its DLL, and a DLL is linked with it
    if (defaultLibAdapters == DefaultLibAdaptersOn && (emitAction == Action::RunJIT || emitAction == Action::BuildDll))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "--default-lib-adapters=on is not supported with --emit="
                                                       << (emitAction == Action::RunJIT ? "jit" : "dll") << "\n";
        return -1;
    }

    // Before program arguments existed a second positional was an error; keep it one wherever
    // nothing would receive it
    if (!programArgs.empty() && (emitAction != Action::RunJIT || newVSCodeFolder || newCMakeFolder || installDefaultLibCmd))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "program arguments are only used with --emit=jit, got '" << programArgs.front() << "'\n";
        return -1;
    }

    // --jit-native exists for the debugger, so it brings the debug info the debugger reads, unless
    // the run asks to be optimized. Off Windows gdb and lldb read the JIT's own debug info already.
    if (jitNative && emitAction == Action::RunJIT)
    {
#ifdef _WIN32
        if (!generateDebugInfo && !(enableOpt.getNumOccurrences() && enableOpt))
        {
            generateDebugInfo.setValue(true);
        }
#else
        llvm::WithColor::warning(llvm::errs(), "tslang")
            << "--jit-native is for Windows debuggers and is ignored here: gdb and lldb debug the JIT as it is\n";
        jitNative.setValue(false);
#endif
    }

    // A JIT run is running the program, not building it, so it optimizes (at --opt_level, 3 unless
    // given) without being asked. Not when asked otherwise: an explicit --opt either way wins, and
    // --opt_level=0 or --di mean an unoptimized run - --opt would strip the debug info.
    if (emitAction == Action::RunJIT && !enableOpt.getNumOccurrences() && optLevel != 0 && !generateDebugInfo)
    {
        enableOpt.setValue(true);
    }

    if (!printBorrowFacts.empty())
    {
        for (auto &[symbol, text] : Dump::readCStringSymbols(printBorrowFacts, SHARED_LIB_BORROW_FACTS))
        {
            llvm::outs() << symbol << '\n' << text;
        }

        return 0;
    }

    if (printDefaultLibDir != DefaultLibKindNotAsked)
    {
        auto triple = llvm::Triple(llvm::Triple::normalize(TargetTriple.empty() ? llvm::sys::getDefaultTargetTriple() : TargetTriple.getValue()));
        llvm::outs() << getDefaultLibSubDir(printDefaultLibDir == DefaultLibKindShared, generateDebugInfo,
                                            memoryModelName(memoryModelOpt), triple) << "\n";
        return 0;
    }

    if (newVSCodeFolder.getValue())
    {
        return createVSCodeFolder(argc, argv);
    }

    if (newCMakeFolder.getValue())
    {
        return createCMakeFolder(argc, argv);
    }

    if (installDefaultLibCmd.getValue())
    {
        return installDefaultLib(argc, argv);
    }

    if (emitAction == Action::DumpAST)
    {
        return dumpAST();
    }

    auto compileOptions = prepareOptions();

    // The collector has no wasm build, so a wasm program under gc would import GC_malloc and the
    // rest from a host that has none - and the link would first fail on a default library that is
    // never built for it, an error that names a folder rather than the cause.
    if (compileOptions.isWasm && compileOptions.needsGCRuntime()
        && (emitAction == Action::BuildExe || emitAction == Action::BuildDll))
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << "-mm=gc (the default) is not available for " << compileOptions.moduleTargetTriple
            << ": the garbage collector has no wasm build. Use -mm=rc, -mm=own or -mm=none.\n";
        return 1;
    }

    if (!prepareDefaultLib(compileOptions))
    {
        return 0;
    }

    readBorrowFacts(compileOptions);
    readLibraryKeysAdapters(compileOptions);
    if (!readOwnFacts(compileOptions))
    {
        return 1;
    }

    // what --jit-native links is the objects the cache keeps
    if (emitAction == Action::RunJIT && jitNative && !compileOptions.jitCache)
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << "--jit-native links the objects of the JIT cache, which is not used with --jit-cache=false, "
               "--dump-object-file or a program read from stdin\n";
        return -1;
    }

    // The JIT with its cache compiles each file it needs by itself, and only if it has to.
    if (emitAction == Action::RunJIT && compileOptions.jitCache)
    {
        compileOptions.saidDiagnostics = std::make_shared<SaidDiagnostics>();
        return runJitCached(argc, argv, compileOptions);
    }

    // once, before a module is finished, and only where an object or assembly is made: an LLVM IR dump for wasm fails
    // with the exception model this sets
    if (emitAction == Action::DumpObj || emitAction == Action::DumpAssembly || emitAction == Action::BuildExe ||
        emitAction == Action::BuildDll)
    {
        prepareCodeGeneration();
    }

    return buildsInParallel(compileOptions) ? buildProgram(argc, argv, compileOptions)
                                            : compileOneAfterAnother(argc, argv, std::move(compileOptions));
}

int compileOneAfterAnother(int argc, char **argv, CompileOptions compileOptions)
{
    // what an imported module is compiled with, for --emit=exe and dll (compileImportedModules): as the program's
    // file is, before compiling it fills in what it found
    // (own refuses to read by a key known at run time)
    compileOptions.readByObjectFiles = !objs.empty() && compileOptions.memoryModel != MemoryModelOwn;
    auto importOptions = compileOptions;
    importOptions.findImportDepth = importOptions.findImportDepth || !objs.empty();

    // If we aren't dumping the AST, then we are compiling with/to MLIR.
    auto mlirContextPtr = createMLIRContext();
    auto &mlirContext = *mlirContextPtr;

    llvm::SourceMgr sourceMgr;
    mlir::OwningOpRef<mlir::ModuleOp> module;
    {
        auto generationTiming = compileTiming().nest("MLIR generation");
        if (auto error = compileTypeScriptFileIntoMLIR(mlirContext, sourceMgr, module, compileOptions))
        {
            return error;
        }
    }

    findSharedLibraries(*module, compileOptions);

    // Under own, a program build compiles the .ts modules it imports first, and its module gets their facts: a call
    // into them is then known to free what it frees, as with --own-facts (plan own-whole-program-facts Task 2). They
    // are known only once the program's module is generated (sourceImports), so the facts are put on it afterwards.
    std::vector<std::string> importObjects;
    std::string importDeclarations;
    auto importsCompiled = false;

    // --emit=exe and dll: the temporary objects of the build, the imports' and the program's, are removed when it is
    // done, linked or failed (#2648; those given with --obj are in neither)
    std::string tempOutputFile;
    llvm::scope_exit removeTemporaryObjects([&] {
        for (auto &object : importObjects)
        {
            removeModuleObject(object);
        }

        removeModuleObject(tempOutputFile);
    });

    auto ownProgramBuild =
        compileOptions.memoryModel == MemoryModelOwn && (emitAction == Action::BuildExe || emitAction == Action::BuildDll);
    auto eraseUnreadSlots = erasesUnreadSlots(compileOptions);
    if (ownProgramBuild || readsClassesOfModules(compileOptions) || (eraseUnreadSlots && emitAction == Action::BuildExe))
    {
        std::vector<std::unique_ptr<GeneratedImport>> generated;
        if (auto error = generateImportedModules(compileOptions.sourceImports, importOptions, generated))
        {
            return error;
        }

        auto generateProgram = [&](const std::vector<std::string> &classesReadByName) {
            auto importsSharedLibrary = compileOptions.importsSharedLibrary;
            module = nullptr;
            compileOptions = importOptions;
            compileOptions.classesReadByName = classesReadByName;
            // (its warnings are said already)
            compileOptions.disableWarnings = true;
            auto generationTiming = compileTiming().nest("MLIR generation");
            auto error = compileTypeScriptFileIntoMLIR(mlirContext, sourceMgr, module, compileOptions);
            compileOptions.disableWarnings = importOptions.disableWarnings;
            compileOptions.importsSharedLibrary = importsSharedLibrary;
            return error;
        };
        auto generateAgain = [&](llvm::ArrayRef<size_t> places, llvm::ArrayRef<std::vector<std::string>> classesReadByName) {
            for (auto place : places)
            {
                if (auto error = place == 0 ? generateProgram(classesReadByName[0])
                                            : generateImportedModule(*generated[place - 1], importOptions, classesReadByName[place]))
                {
                    return error;
                }
            }

            return 0;
        };
        if (auto error = runProgramSteps(module, compileOptions, generated, generateAgain))
        {
            return error;
        }

        std::string importFacts;
        if (ownProgramBuild)
        {
            // ...and every class no module of a program extends from another is taken as extended by none (Task 3):
            // only an executable (a DLL's classes are extended by whatever loads it), built from source alone
            auto programClosed = emitAction == Action::BuildExe && objs.empty() && libs.empty() && ownFacts.empty() &&
                                 compileOptions.sharedLibraryImports.empty() && !compileOptions.importsSharedLibrary &&
                                 !compileOptions.importCycle;
            llvm::StringSet<> extendedOutside;
            programClosed = programClosed && mlir::typescript::collectClassesExtendedOutside(*module, extendedOutside);
            for (auto &entry : generated)
            {
                programClosed = programClosed && !entry->options.importCycle &&
                                mlir::typescript::collectClassesExtendedOutside(*entry->module, extendedOutside);
            }

            if (programClosed)
            {
                std::vector<std::string> names;
                for (auto &entry : extendedOutside)
                {
                    names.push_back(entry.getKey().str());
                }

                llvm::sort(names);
                compileOptions.programClosed = true;
                compileOptions.classesExtendedOutside = names;
                for (auto &entry : generated)
                {
                    entry->options.programClosed = true;
                    entry->options.classesExtendedOutside = names;
                }
            }
        }

        if (auto error = finishImportedModules(argc, argv, generated, compileOptions.sourceImports, importDeclarations, importObjects,
                                               ownProgramBuild ? &importFacts : nullptr))
        {
            return error;
        }

        importsCompiled = true;
        if (!importFacts.empty())
        {
            compileOptions.importedOwnFacts += importFacts;
            typescript::addImportedOwnFactsToModule(*module, compileOptions.importedOwnFacts);
        }
    }
    else if (eraseUnreadSlots)
    {
        mlir::typescript::planUnreadVirtualSlotsOfProgram({*module});
    }

    if (emitAction == Action::RunJIT)
    {
        closeJitProgram(*module, compileOptions);
    }

    if (auto error = runMLIRPasses(mlirContext, sourceMgr, module, compileOptions))
    {
        return error;
    }

    // --emit=check: the passes printed what they found; no code is made from the module
    if (emitAction == Action::Check)
    {
        return 0;
    }

    // If we aren't exporting to non-mlir, then we are done.
    bool isOutputingMLIR = emitAction <= Action::DumpMLIRLLVM;
    if (isOutputingMLIR)
    {
        module->dump();
        return 0;
    }

    // Check to see if we are compiling to LLVM IR.
    if (emitAction == Action::DumpLLVMIR || emitAction == Action::DumpByteCode)
    {
        return dumpLLVMIR(*module, compileOptions);
    }

    if (emitAction == Action::DumpObj || emitAction == Action::DumpAssembly)
    {
        // a module compiled on its own runs its top-level code after that of the modules it imports, as the JIT and
        // --emit=exe run them (#1543): by the link order of the objects, `const n = w.length` read an import's `w`
        // not made yet. One that imports none keeps its constructors as they are, before every one of these.
        if (!compileOptions.constructorOrder && compileOptions.importDepth > 0)
        {
            compileOptions.constructorOrder = IMPORTER_OBJECT_CONSTRUCTOR_ORDER +
                (std::min)(compileOptions.importDepth, FIRST_IMPORT_CONSTRUCTOR_ORDER - IMPORTER_OBJECT_CONSTRUCTOR_ORDER - 1);
        }

        return dumpObjOrAssembly(argc, argv, *module, compileOptions);
    }

    if (emitAction == Action::BuildExe || emitAction == Action::BuildDll)
    {
        tempOutputFile = moduleObjectPath(programObjectName(), compileOptions.sourceImports.size());
        compileOptions.constructorOrder = PROGRAM_CONSTRUCTOR_ORDER;
        auto result = dumpObjOrAssembly(argc, argv, Action::DumpObj, tempOutputFile, *module, compileOptions);
        if (result != 0)
        {
            return result;
        }

        if (!importsCompiled)
        {
            if (auto error = compileImportedModules(argc, argv, compileOptions.sourceImports, importOptions,
                                                    importDeclarations, importObjects))
            {
                return error;
            }
        }

        compileOptions.libraryDeclarations += importDeclarations;
        auto built = buildExe(argc, argv, tempOutputFile, compileOptions, importObjects);
        if (built == 0 && programNeedsObjects(compileOptions))
        {
            removeTemporaryObjects.release();
        }

        return built;
    }

    // Otherwise, we must be running the jit.
    if (emitAction == Action::RunJIT)
    {
        return runJit(argc, argv, *module, compileOptions);
    }

    llvm::WithColor::error(llvm::errs(), "tslang") << "No action specified (parsing only?), use -emit=<action>\n";
    return -1;
}
