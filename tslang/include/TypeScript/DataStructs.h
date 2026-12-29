#ifndef TYPESCRIPT_DATASTRUCT_H_
#define TYPESCRIPT_DATASTRUCT_H_

#include "TypeScript/TypeScriptCompiler/Defines.h"
#include "TypeScript/TargetInfo.h"

#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

class SaidDiagnostics;

// -mm=own, --own-fallback: what inference does where it cannot prove a move or a borrow.
enum class OwnFallback
{
    Error, // report an error
    Count  // keep rc's count for that object, with a warning
};

struct CompileOptions
{
    bool isJit;
    enum MemoryModel memoryModel;
    bool enableBuiltins;
    bool noDefaultLib;
    std::string defaultDeclarationTSFile;
    bool disableWarnings;
    bool generateDebugInfo;
    bool lldbDebugInfo;
    std::string moduleTargetTriple;
    TargetInfo targetInfo;

    // Pointer/size width in bits. Kept as an accessor rather than a field so it cannot drift
    // away from targetInfo, which is the single place the target's width is decided.
    int sizeBits() const
    {
        return static_cast<int>(targetInfo.pointerBits);
    }

    // The bytes every heap block reserves in front of its payload, on every target: a 32-bit length (a
    // string's; unused in other blocks), then the 32-bit count (Defines.h, HEAP_BLOCK_IMMORTAL) right in
    // front of the payload. Eight, so that a payload is 8-aligned on a 32-bit target too: a 64-bit atomic
    // (Atomics on a BigInt64Array) traps on an address that is not on wasm32. A cross-module contract:
    // modules and the default library built with a compiler that disagrees on it cannot be linked together.
    static constexpr int heapBlockHeaderBytes = 8;
    static constexpr int heapBlockCountBytes = 4;
    bool isWasm;
    bool isWindows;
    // Bionic has its own assert entry points (__assert/__assert2), not glibc's __assert_fail
    bool isAndroid = false;
    // wasm32/wasm64 other than Emscripten: try/catch is wasm exception handling (the
    // exception-handling feature), its landing pads made funclets by WasmExceptionPass
    bool wasmExceptions = false;
    // a wasm program (not Emscripten) that starts threads: its memory is imported and shared, which
    // the host's workers instantiate the module with (set when the module calls tslang_thread_spawn; the link looks in
    // the other objects, exe.cpp)
    bool wasmThreads = false;
    bool isExecutable;
    bool isDLL;

    // Whether this compilation is building the module that holds the program's entry point, and
    // so has to have a `main` even when the root holds no code to put in one. `--emit=jit` and
    // `--emit=exe` answer that by themselves. `--emit=obj` cannot: the same action compiles the
    // program and every library linked beside it, so a program built that way says so with
    // `--entry-point`. Without that, a library whose root merely initializes a variable would
    // define `main` too, and two of them fail to link with "duplicate symbol: main".
    bool generateEntryPoint;
    // the driver compiles this module for a program that imports it: its `main` is a function like any other, named
    // with its module as the importer names it (#1577), and not the program's
    bool compiledAsImport = false;
    // --export filters: `all`, `none`, names or globs, `!name` to exclude; empty means the
    // `export` keyword decides (see MLIRExportFilter.h)
    std::vector<std::string> exportFilters;
    bool embedExportDeclarations;
    std::string outputFolder;
    bool appendGCtorsToMethod;
    bool strictNullChecks;
    bool enableFastMath;
    // --fast-reductions: a floating-point sum or product carried around a loop may be reordered, so the
    // vectorizer takes it (FastReductionsPass); off by default, as JavaScript adds in the program's order
    bool fastReductions = false;
    // --check-reads: an array element read outside the array is a RangeError (ArrayReadCheckPass); off by default,
    // when such a read gives whatever the memory there holds (user ruling 2026-12-08)
    bool checkReads = false;
    // TBAA alias tags on the loads and stores whose memory is known (LowerToLLVM/AliasTags.h): only with --opt,
    // and not with --no-alias-tags
    bool aliasTags = false;
    // array loops split before the vectorizer (ArrayLoopIntBoundPass, ArrayGrowVersioningPass, non-trivial
    // unswitching, IRCE): only with --opt, and not with --no-loop-splitting
    bool loopSplitting = false;
    // --gpu-arch: what gpuLaunch's kernels are compiled for (sm_*, gfx*, intel/spirv), each into the program
    // with the runtime picking the one a driver on the machine runs (tslang/gpu.cpp); empty = every GPU this
    // tslang can compile for, by default (TSLANG_GPU_ARCH when it is set)
    std::vector<std::string> gpuArchs;
    // --sanitize=address: the program is instrumented with AddressSanitizer and linked with its runtime
    // (transform.cpp, exe.cpp); Linux executables only
    bool sanitizeAddress = false;
    // --check-string-length: each read of a string's stored length compares it with the text's, and stops the program
    // when they differ (LLVMCodeHelperBase::getStringLength)
    bool checkStringLength = false;
    // JSX (.tsx), as tsc's "jsx", "jsxFactory" and "jsxFragmentFactory": empty = the default (react; the
    // default library's h; Fragment). A file's @jsx / @jsxFrag / @jsxRuntime comment wins (MLIRGenJsx.cpp).
    std::string jsxMode;
    std::string jsxFactory;
    std::string jsxFragmentFactory;

    // Whether the module imports a tslang shared library (`import './lib'` resolving to a DLL).
    // Set once the module is generated, and read when linking: under `-mm=gc` such a program must
    // take its collector from gc.dll, like the library does, because two statically linked
    // collectors in one process each free what only the other's memory references.
    // See docs/single-gc-collector-design.md.
    bool importsSharedLibrary = false;

    // Under the JIT: every .ts module is compiled into an object of its own, kept in a cache
    // folder (`__jit` beside the source), and the objects are loaded side by side - so an import
    // pointing to a .ts file is a declaration, as it is compiled. Off (`--jit-cache=false`), the
    // imported file is included with its bodies into the one module the JIT runs.
    bool jitCache = false;

    // This process compiles several files that read the same ones: a parse is kept and used again by another compile
    // (MLIRGenModule.cpp, parsePool). The JIT cache's, and --emit=exe's with more than one of --jobs.
    bool sharesParses = false;

    // Filled while the module is generated, for the JIT cache: the .ts files imported, directly
    // or through another import, each after the ones it imports (canonical paths), and the
    // shared libraries imported, whose declarations the module was generated against.
    std::vector<std::string> sourceImports;
    // ...of them, those this module's own files import, in their order: what is loaded beside its object. The rest are
    // the imports' own to name, and may stop being that with this module as it was (#2629).
    std::vector<std::string> directImports;
    // what an import's name was looked for at and not found (a file or a folder that would be taken instead, were it
    // there), and what was read to find it (package.json): absolute paths (#2631)
    llvm::StringSet<> importsNotFoundAt;
    llvm::StringSet<> importResolutionFiles;
    // Classes of this module another module of the program reads by name through a base of theirs (`x[key]` of an
    // `any`, or by a key known at run time): their member tables get their keys, as if this module read them so
    // (#2624). Only the driver knows, once it has generated every module (classesReadElsewhere): it then generates
    // the module again, with these.
    std::vector<std::string> classesReadByName;
    // ...and an object file is linked in, which may read any of them so (#2639)
    bool readByObjectFiles = false;
    // --emit=exe: the functions some module of the program names and does not define (collectFunctionsUsedOutside),
    // which the module that does define them keeps external (internalizeModulePrivateFunctions, #2628). Null when the
    // driver has not seen every module of the program.
    std::shared_ptr<const llvm::StringSet<>> functionsUsedOutside;
    std::vector<std::string> sharedLibraryImports;
    // ...of them, those imported `@static` (not loaded at run time)
    std::vector<std::string> staticSharedLibraryImports;

    // Under the JIT cache: modules compiled already, by canonical path - the declarations their
    // objects export (the text LibraryDeclarations.h describes) and the .ts modules each imports,
    // directly or through another, each after the ones it imports (its sourceImports). An import
    // of one of them is declared from these instead of generating its source (mlirGenInclude):
    // the module's own object holds what they declare.
    struct ModuleDeclarations
    {
        std::string text;
        std::vector<std::string> imports;
        // the shared libraries it imports, and whether at run time (dynamic): its declarations name theirs
        std::vector<std::pair<std::string, bool>> libraries;
    };
    std::map<std::string, ModuleDeclarations> moduleDeclarations;
    // every statement of those declarations generated, not only what the program reaches (findReachedDeclarations):
    // the modules compiled earlier in a JIT cache run, whose object must be the one their sources would give
    bool declareAllModuleDeclarations = false;
    // The module's exported declarations, taken out of its LLVM IR to be written beside the
    // library (TypeScript/LibraryDeclarations.h); empty when it exports nothing.
    std::string libraryDeclarations;
    // The borrow facts (__tsborrow_ texts, concatenated) of the libraries this program is linked
    // statically against or, under the JIT, loads: see
    // docs/superpowers/specs/2026-10-18-borrow-facts-across-modules-design.md. Empty: none.
    std::string importedBorrowFacts;
    // the files they were read from: a JIT cache entry depends on them
    std::vector<std::string> importedBorrowFactsFiles;
    // The own facts (__tsownfacts_ texts, concatenated) of the objects named by --own-facts: the
    // modules this one imports, compiled under -mm=own. Empty: none.
    std::string importedOwnFacts;
    // the files they were read from: a JIT cache entry depends on them
    std::vector<std::string> importedOwnFactsFiles;
    // The keys adapters (`.any_keys_<hash><type>`) the static default library this program is linked with defines, by
    // symbol: its Error classes' are taken from it (readLibraryKeysAdapters). Empty: every adapter is generated.
    std::set<std::string> libraryKeysAdapters;
    // an import led back to a file still being generated: the modules in the cycle cannot be
    // compiled one by one (the JIT cache then compiles the program as one module)
    bool importCycle = false;
    // --emit=exe and dll: where the module's top-level code runs among those linked with it (#1543): its global
    // constructors are made one, of this priority (obj.cpp, joinGlobalConstructors). 0: each keeps its own
    int constructorOrder = 0;
    // how deep the module's imports of source modules go (MLIRGenImpl::importDepthOf): 0 with none. Found only for
    // --emit=obj and asm (findImportDepth), whose object runs its top-level code by it, and for the modules compiled
    // with a program an object is given to (#2649)
    bool findImportDepth = false;
    int importDepth = 0;
    // -mm=own, a program build (plan own-whole-program-facts Task 3): the driver compiled every module of the program
    // from source in this run (no --obj, --lib, --own-facts or shared library, no import cycle, --emit=exe), and
    // these are the classes a module of it extends that another defines. Every other class is extended by none.
    bool programClosed = false;
    std::vector<std::string> classesExtendedOutside;
    // Not null: the diagnostics the passes report are written here, not printed - a module the JIT cache may compile
    // again once what it imports is compiled, whose first errors may not be its last (TSLANG 259)
    std::string *heldPassDiagnostics = nullptr;
    // Not null: what generating the program's other files printed, not printed again (DiagnosticHelper.h, #2646)
    std::shared_ptr<SaidDiagnostics> saidDiagnostics;
    // --split-dwarf-output, --emit=exe and dll: goes in the .dwo file's name, one file for each module the program
    // imports (moduleDwoPath, #2650). Empty for the program's own module.
    std::string dwoModuleName;

    // Where the messages about this module are written (errors, warnings, notes), so that a module compiled beside
    // others can hold its own (tslang/heldmessages.h). Null: stderr.
    llvm::raw_ostream *messages = nullptr;

    llvm::raw_ostream &messageStream() const
    {
        return messages ? *messages : llvm::errs();
    }

    // Whether the Boehm runtime has to be present. Only `gc` needs it: it is the model whose
    // reclamation *is* the collector. `rc` frees through the reference counts it maintains and
    // `none` frees nothing, so both allocate straight from `malloc` and neither links libgc.
    //
    // This was true for `rc` too while the retain/release insertion points were being built
    // (§9.6 through §9.27). Boehm collecting behind them made a missing release invisible, which
    // was the point at the time - but it also meant no memory measurement taken under `rc` said
    // anything about reference counting, since the collector was doing the reclaiming either
    // way. See docs/reference-counting-evaluation.md §9.28.
    bool needsGCRuntime() const
    {
        return memoryModel == MemoryModelGC;
    }

    // Whether allocations maintain a reference count in the block header.
    bool isRefCounted() const
    {
        return memoryModel == MemoryModelRC;
    }

    // --atomic-rc: every reference count change is an atomic read-modify-write, so objects may
    // be shared between threads under `rc`. `own` counts only Shared<T> handles, which exist to be
    // shared, so it always counts them atomically; `Shared.share` has nothing to mark there.
    bool atomicRC = false;

    bool atomicRefCounts() const
    {
        return (isRefCounted() && atomicRC) || memoryModel == MemoryModelOwn;
    }

    // --own-fallback=count: under `own`, an object whose ownership inference cannot prove keeps rc's
    // count instead of being an error.
    OwnFallback ownFallback = OwnFallback::Error;

    bool ownCountsFallback() const
    {
        return memoryModel == MemoryModelOwn && ownFallback == OwnFallback::Count;
    }

    // Whether the ownership operations are live and lower to code - retains and releases under
    // `rc`, releases that destroy under `own`. Where only the count itself matters, the
    // question is isRefCounted().
    bool tracksOwnership() const
    {
        return memoryModel == MemoryModelRC || memoryModel == MemoryModelOwn;
    }

    // Not an option: the LLVM globals of the module the LLVM lowering pass is converting, there
    // only while it converts (LowerToLLVM/LLVMGlobalsIndex.h). The lowering helpers are built
    // from these options everywhere, so this is how they reach it. A typescript::LLVMGlobalsIndex,
    // untyped because this header declares no namespace: read it with LLVMGlobalsIndex::of.
    void *llvmGlobalsIndex = nullptr;
};

#endif // TYPESCRIPT_DATASTRUCT_H_