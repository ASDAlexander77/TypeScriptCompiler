#include "TypeScript/DataStructs.h"
#include "TypeScript/MemberTableCheck.h"

#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Support/Timing.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ExecutionEngine/JITEventListener.h"
#include "llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/SectionMemoryManager.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Memory.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"

#include <cstdio>
#include <cfloat>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <typeinfo>
#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "llvm/TargetParser/Host.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/PrettyStackTrace.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/ManagedStatic.h"

#include "TypeScript/Defines.h"
#include "TypeScript/UncaughtStackTrace.h"

#include "llvm/Object/SymbolSize.h"

#include "jitcache.h"
#include "llvmdiagnostics.h"

#ifdef _WIN32
#include <mimalloc.h>
// large blocks each at a place of their own in a 4 KiB page, as an executable's (GitHub #1153)
#include "TypeScript/MimallocLargeBlocks.h"

#include "TypeScript/ProcessHeap.h"
#endif

// From TypeScript/ObjDumper.h, which cannot be included here: its llvm/BinaryFormat/COFF.h
// collides with the IMAGE_* macros <windows.h> defines above.
namespace Dump
{
    bool containsGarbageCollector(llvm::StringRef);
}

#define DEBUG_TYPE "tslang"

namespace cl = llvm::cl;

extern cl::opt<bool> enableOpt;
extern cl::opt<int> optLevel;
extern cl::opt<int> sizeLevel;
extern cl::list<std::string> clSharedLibs;
extern cl::opt<bool> dumpObjectFile;
extern cl::opt<std::string> objectFilename;
extern cl::opt<std::string> mainFuncName;
extern cl::opt<std::string> inputFilename;
extern cl::list<std::string> programArgs;
extern cl::opt<bool> jitNative;
extern cl::opt<bool> processHeap;
extern cl::opt<bool> verbose;

// obj
extern cl::opt<std::string> TargetTriple;

std::string getDefaultLibPath();
std::string getTslangLibPath();
std::string mergeWithDefaultLibPath(std::string, std::string);
std::string getDefaultLibSubDir(bool, bool, const char *, const llvm::Triple &);
std::string getDefaultLibBinary(bool, const CompileOptions &, const llvm::Triple &);
std::string makeAbsolutePath(std::string);
std::string getExecutablePath(const char *);

int registerMLIRDialects(mlir::ModuleOp);
std::string takeLibraryDeclarations(llvm::Module &, llvm::StringRef);
mlir::TimingScope &compileTiming();
void reportCompileTiming();
namespace llvm { class TargetMachine; }
std::function<llvm::Error(llvm::Module *)> getTransformer(bool, int, int, CompileOptions &, llvm::TargetMachine *);

// gpuLaunch's runtime (lib/TypeScriptAsyncRuntime/GpuRuntime.c); the images are its TsGpuImage table
extern "C" void __tslang_gpu_run(const void *images, int32_t imageCount, const char *kernelName, int32_t n,
                                 int32_t argc, const int32_t *kinds, const int64_t *argv, const int32_t *shape);
extern "C" void __tslang_gpu_batch_begin(void *(*alloc)(size_t), void (*release)(void *));
extern "C" void __tslang_gpu_batch_end(void);
extern "C" void __tslang_gpu_launches_begin(void *(*alloc)(size_t), void (*release)(void *));
extern "C" void __tslang_gpu_launches_end(void);
extern "C" void __tslang_gpu_cpu_only(const char *what);
extern "C" int __tslang_gpu_finish(void);
extern "C" void *__tslang_gpu_array_new(const void *images, int32_t imageCount, const void *from, int64_t length,
                                        int32_t elementSize, const void *collector);
extern "C" void __tslang_gpu_array_read(void *array, void *host, int32_t elementSize);
extern "C" void __tslang_gpu_array_write(void *array, void *host, int32_t elementSize);
extern "C" void __tslang_gpu_array_write_part(void *array, void *host, int32_t elementSize, int64_t at, int64_t from,
                                              int64_t count);
extern "C" void __tslang_gpu_array_free(void *array);
extern "C" void __tslang_gpu_array_back(void *array);
extern "C" int64_t __tslang_gpu_array_length(void *array);
extern "C" void __tslang_gpu_past_end(void);
extern "C" void __tslang_gpu_print_to(void *replay);
extern "C" void __tslang_gpu_sync(void);
// -mm=rc's and -mm=own's (and a class's for any model): its counts and frees in a batch, its tags
extern "C" void *__tslang_gpu_array_counted_alloc(size_t bytes);
extern "C" void __tslang_gpu_array_permute(void *array, void *order, int32_t elementSize);
extern "C" void __tslang_gpu_array_release(void *given);
extern "C" void __tslang_gpu_class(const void *vtable, const char *tag);
extern "C" void __tslang_gpu_counted(void);
extern "C" void __tslang_gpu_field(const void *vtable, int64_t offset, const char *tag);
extern "C" void __tslang_gpu_freeing(const void *block);
extern "C" void __tslang_gpu_hold(const void *key, void *owner, const char *tag);
extern "C" void __tslang_gpu_keep(const void *key);
extern "C" void __tslang_gpu_own(void);
extern "C" void *__tslang_npu_array_new(const void *from, int64_t length, const void *collector);
extern "C" int64_t __tslang_npu_array_length(void *array);
extern "C" void *__tslang_npu_array_view(void *array);
extern "C" void __tslang_npu_array_read(void *array, void *host);
extern "C" void __tslang_npu_array_write(void *array, void *host);
extern "C" void __tslang_npu_array_write_part(void *array, void *host, int64_t at, int64_t from, int64_t count);
extern "C" void __tslang_npu_array_free(void *array);
extern "C" void *__tslang_npu_array_counted_alloc(size_t bytes);
extern "C" void __tslang_npu_array_release(void *given);
extern "C" void __tslang_npu_matmul(void *c, void *a, void *b, int m, int n, int k, int form);
extern "C" void __tslang_npu_run_begin(const char *program);
extern "C" void __tslang_npu_run_input(void *array, int rank, int d0, int d1, int d2, int d3, int d4);
extern "C" void __tslang_npu_run_end(void *result);
extern "C" void __tslang_npu_run_output(void *array);
extern "C" void __tslang_npu_group_begin();
extern "C" void __tslang_npu_run_number(double value);
extern "C" void __tslang_npu_run_window(void *x, int offset, int n);
extern "C" void __tslang_npu_run_mask(int op, double bound, int n);
extern "C" void __tslang_npu_run_stride(void *x, double scale, double offset, int n);
extern "C" void __tslang_npu_run_gather(void *x, void *index, double scale, double offset, int n);
extern "C" void __tslang_npu_run_gather_int(void *x, void *index, double scale, double offset, int n);
extern "C" void __tslang_npu_run_gather_number(void *x, void *index, double scale, double offset, int n);
extern "C" void __tslang_npu_run_mask_int(void *index, int op, double bound, int n);
extern "C" void __tslang_npu_run_mask_number(void *index, int op, double bound, int n);
extern "C" void __tslang_npu_run_values(int n);
extern "C" void __tslang_npu_run_value(int k, double value);
extern "C" void __tslang_npu_run_elements(void *x, int n);
extern "C" void __tslang_npu_run_element(int k, double index);
extern "C" void __tslang_npu_group_end();
extern "C" void __tslang_gpu_seed(int64_t);

// the f16 conversions LLVM calls (lib/TypeScriptAsyncRuntime/Half*.c, compiler-rt's), in its half ABI
#include "../lib/TypeScriptAsyncRuntime/HalfFloatAbi.h"
// the adapters of functions compared across libraries: an executable links TypeScriptAsyncRuntime's
#include "../lib/TypeScriptAsyncRuntime/FunctionAdapters.inc"
extern "C" tslang_half_t __truncsfhf2(float);
extern "C" tslang_half_t __truncdfhf2(double);
extern "C" float __extendhfsf2(tslang_half_t);
extern "C" double __extendhfdf2(tslang_half_t);
extern "C" double __tslang_gpu_clock(void);
extern "C" void __tslang_gpu_vtables_to(const void *vtables, int32_t count);

using MlirRunnerInitFn = void (*)(llvm::StringMap<void *> &);
using MlirRunnerDestroyFn = void (*)();

int loadLibrary(mlir::SmallString<256> &libPath, llvm::StringMap<void *> &exportSymbols, mlir::SmallVector<MlirRunnerDestroyFn> &destroyFns)
{
    LLVM_DEBUG(llvm::dbgs() << "loading lib at path: " << libPath.c_str() << "\n";);

    std::string errMsg;
    auto lib = llvm::sys::DynamicLibrary::getPermanentLibrary(libPath.c_str(), &errMsg);

    if (errMsg.size() > 0)
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "Loading error lib: " << errMsg << "\n";
        return -1;
    }

    LLVM_DEBUG(llvm::dbgs() << "loaded path: " << libPath.c_str() << "\n";);

    void *initSym = lib.getAddressOfSymbol("__mlir_execution_engine_init");
    if (!initSym)
    {
        LLVM_DEBUG(llvm::dbgs() << "missing __mlir_execution_engine_init";);
    }

    void *destroySim = lib.getAddressOfSymbol("__mlir_execution_engine_destroy");
    if (!destroySim)
    {
        LLVM_DEBUG(llvm::dbgs() << "missing __mlir_execution_engine_destroy";);
    }

    // Library does not support mlir runner, load it with ExecutionEngine.
    if (!initSym || !destroySim)
    {
        return 0;
    }

    LLVM_DEBUG(llvm::dbgs() << "added path: " << libPath.c_str() << "\n";);

    auto initFn = reinterpret_cast<MlirRunnerInitFn>(initSym);
    initFn(exportSymbols);

    auto destroyFn = reinterpret_cast<MlirRunnerDestroyFn>(destroySim);
    destroyFns.push_back(destroyFn);

    return 0;
}

#ifdef _WIN64
// The JIT'd objects' address ranges and image bases, needed by the _CxxThrowException shim
// below: one for the program, and under the JIT cache one more for each module it imports, each
// with the base RTDyld resolved that object's RVAs against. Filled in by JitSectionMemoryManager.
struct JitImage
{
    uint64_t base;
    uint64_t end;
};
static std::deque<JitImage> jitImages;
#endif

// A SectionMemoryManager that makes JIT'd code behave like AOT'd code:
//
// 1. GC roots. JIT'd globals live in RTDyld-allocated data sections (plain
//    VirtualAlloc/mmap memory), which the Boehm GC does not scan: for AOT binaries
//    the loader-mapped data segment is registered as a root set automatically, but
//    in the JIT an object reachable only from a global (e.g. a static class member)
//    is collected on the first GC cycle and its memory recycled. Register every RW
//    data section via GC_add_roots, resolved dynamically from the already-loaded
//    TypeScriptRuntime library so this stays inert under -mm=none.
//
// 2. Win64 unwind info. LLVM's RTDyld never registers .pdata with the OS
//    (RTDyldMemoryManager::registerEHFramesInProcess only speaks the Itanium
//    __register_frame protocol), so a C++ exception thrown from JIT'd code aborts:
//    RtlUnwindEx finds no RUNTIME_FUNCTION for JIT PCs and never reaches the catch
//    funclet. Register every .pdata section RTDyld hands us with
//    RtlAddFunctionTable, using the same "image base" RTDyld resolves
//    IMAGE_REL_AMD64_ADDR32NB relocations against: the lowest section load address
//    (see RuntimeDyldCOFFX86_64::getImageBase).
//
// 3. Executable read-only data (Win64). For external ADDR32NB targets — e.g. the
//    __CxxFrameHandler3 personality referenced from .xdata — RTDyld materializes a
//    jump thunk in the *referencing* section's stub area, and the OS exception
//    dispatcher calls through it. Read-only sections therefore must be mapped
//    executable: they are allocated from the read-only pool like any, and their pages
//    made read+execute in finalizeMemory.
//
//    They used to be routed through the code allocator instead. The reservation (4) sizes
//    the code pool for the code alone, so a program whose read-only data outgrew the
//    page-rounding slack overflowed it, and the rest went to a fresh mapping wherever the OS
//    put it - below the reserved block in about a third of runs, where an ADDR32NB
//    relocation to it falls below the image base: "LLVM ERROR: IMAGE_REL_AMD64_ADDR32NB
//    relocation requires an ordered section layout".
class JitSectionMemoryManager : public llvm::SectionMemoryManager
{
    using GCRootsFn = void (*)(void *, void *);
    // (see jitEnableGCThreads below for the matching stand-in)

  public:
    // 4. One contiguous reservation, laid out code first (item 5am).
    //
    // RTDyld resolves every IMAGE_REL_AMD64_ADDR32NB relocation against an "image base" it
    // defines as the LOWEST section load address, so whatever datum lands there has RVA 0 - and
    // RVA 0 is what the MSVC C++ EH encoding uses as its "none" sentinel. A catch clause whose
    // `??_R0*@8` type descriptor landed at the base therefore read `dispType == 0`, which is
    // `catch(...)`: the clause still caught, so nothing looked wrong, but a catch-all has no
    // catch object, so the value was never copied and the variable read uninitialised stack.
    // Ahead of time this cannot happen - RVA 0 of a PE is the DOS header, never a datum.
    //
    // `reserveAllocationSpace` takes one block and lays it out code, then read-only, then
    // read-write, so the lowest section is always code. No field in the MSVC EH encoding reads a
    // *code* RVA of 0 as "none", so the collision has nowhere left to land. Section 9.66.
    //
    // The cost of the flag is that all memory is pre-allocated from the sizes RTDyld computes up
    // front, and an allocation beyond them fails rather than growing.
    JitSectionMemoryManager() : llvm::SectionMemoryManager(nullptr, /*ReserveAlloc=*/true)
    {
    }

    // The size of the block the base reserves, as it computes it (SectionMemoryManager.cpp), for
    // the check in finalizeMemory: a manager serves one object, so this is called once.
    void reserveAllocationSpace(uintptr_t codeSize, llvm::Align codeAlign, uintptr_t roDataSize, llvm::Align roDataAlign,
                                uintptr_t rwDataSize, llvm::Align rwDataAlign) override
    {
        static const uint64_t pageSize = llvm::sys::Process::getPageSizeEstimate();
        auto required = [&](uintptr_t size, llvm::Align align) -> uint64_t {
            if (size == 0)
            {
                return 0;
            }

            auto alignment = llvm::Align(std::max<uint64_t>(align.value(), 8));
            return llvm::alignTo(llvm::alignTo(size, alignment) + alignment.value(), pageSize);
        };

        reservedSize = reservedSize == 0 && sectionsEnd == 0
                           ? required(codeSize, codeAlign) + required(roDataSize, roDataAlign) + required(rwDataSize, rwDataAlign)
                           : 0;
        llvm::SectionMemoryManager::reserveAllocationSpace(codeSize, codeAlign, roDataSize, roDataAlign, rwDataSize, rwDataAlign);
    }

    uint8_t *allocateCodeSection(uintptr_t size, unsigned alignment, unsigned sectionID,
                                 llvm::StringRef sectionName) override
    {
        auto *addr = llvm::SectionMemoryManager::allocateCodeSection(size, alignment, sectionID, sectionName);
        noteSectionAddress(addr, size);
        return addr;
    }

    uint8_t *allocateDataSection(uintptr_t size, unsigned alignment, unsigned sectionID,
                                 llvm::StringRef sectionName, bool isReadOnly) override
    {
        auto *addr = llvm::SectionMemoryManager::allocateDataSection(size, alignment, sectionID, sectionName, isReadOnly);
        noteSectionAddress(addr, size);
#ifdef _WIN64
        if (isReadOnly && addr != nullptr)
        {
            // see (3): unwind personality thunks live in read-only sections
            readOnlySections.push_back({addr, size});
        }
#endif

        if (!isReadOnly && addr != nullptr)
        {
            if (auto addRoots = reinterpret_cast<GCRootsFn>(
                    llvm::sys::DynamicLibrary::SearchForAddressOfSymbol("GC_add_roots")))
            {
                addRoots(addr, addr + size);
                gcRootSections.push_back({addr, size});
            }
        }

        return addr;
    }

#ifdef _WIN64
    // see (3): the base makes the read-only sections read-only; their pages hold nothing else (the
    // pool is page-aligned, in the reservation (4) as in a mapping of its own), so they become
    // read+execute as they are
    bool finalizeMemory(std::string *errMsg = nullptr) override
    {
        if (llvm::SectionMemoryManager::finalizeMemory(errMsg))
        {
            return true;
        }

        // Every section is meant to come from the reserved block (4). One that did not was given a
        // mapping of its own wherever the OS put it, and one below the block falls below the image
        // base its ADDR32NB relocations are resolved against - the failure (3) describes, in some
        // runs only. Its spans and the block's are page-aligned, and the block starts at its first
        // section, so a span wider than the block always means one went outside it: this says so
        // in every run, as a warning, rather than failing in a few.
        if (reservedSize > 0 && sectionsEnd - imageBase > reservedSize)
        {
            llvm::errs() << "warning: a JIT'd section is outside the block reserved for its object (" << (sectionsEnd - imageBase)
                         << " bytes used, " << reservedSize << " reserved)\n";
        }

        static const auto pageSize = llvm::sys::Process::getPageSizeEstimate();
        for (auto &section : readOnlySections)
        {
            auto start = llvm::alignDown(reinterpret_cast<uintptr_t>(section.first), pageSize);
            auto end = llvm::alignTo(reinterpret_cast<uintptr_t>(section.first) + section.second, pageSize);
            llvm::sys::MemoryBlock block(reinterpret_cast<void *>(start), end - start);
            if (auto ec = llvm::sys::Memory::protectMappedMemory(block, llvm::sys::Memory::MF_READ | llvm::sys::Memory::MF_EXEC))
            {
                if (errMsg)
                {
                    *errMsg = ec.message();
                }

                return true;
            }
        }

        readOnlySections.clear();
        return false;
    }

    void registerEHFrames(uint8_t *addr, uint64_t loadAddr, size_t size) override
    {
        auto entryCount = size / sizeof(RUNTIME_FUNCTION);
        if (entryCount == 0 || imageBase == 0)
        {
            return;
        }

        if (RtlAddFunctionTable(reinterpret_cast<PRUNTIME_FUNCTION>(addr), static_cast<DWORD>(entryCount), imageBase))
        {
            functionTables.push_back(reinterpret_cast<PRUNTIME_FUNCTION>(addr));
        }
    }

    void deregisterEHFrames() override
    {
        for (auto *table : functionTables)
        {
            RtlDeleteFunctionTable(table);
        }

        functionTables.clear();
    }
#endif

    ~JitSectionMemoryManager() override
    {
        if (auto removeRoots = reinterpret_cast<GCRootsFn>(
                llvm::sys::DynamicLibrary::SearchForAddressOfSymbol("GC_remove_roots")))
        {
            for (auto &section : gcRootSections)
            {
                removeRoots(section.first, section.first + section.second);
            }
        }
    }

  private:
    void noteSectionAddress(uint8_t *addr, uintptr_t size)
    {
        if (addr == nullptr)
        {
            return;
        }

        if (imageBase == 0 || reinterpret_cast<uint64_t>(addr) < imageBase)
        {
            imageBase = reinterpret_cast<uint64_t>(addr);
        }

        sectionsEnd = (std::max)(sectionsEnd, reinterpret_cast<uint64_t>(addr) + size);

#ifdef _WIN64
        // a memory manager serves one object: its image is the span of its sections
        if (image == nullptr)
        {
            jitImages.push_back({imageBase, imageBase});
            image = &jitImages.back();
        }

        image->base = imageBase;
        image->end = (std::max)(image->end, reinterpret_cast<uint64_t>(addr) + size);
#endif
    }

    uint64_t imageBase = 0;
    uint64_t sectionsEnd = 0;
    uint64_t reservedSize = 0;
#ifdef _WIN64
    JitImage *image = nullptr;
#endif
    mlir::SmallVector<std::pair<uint8_t *, uintptr_t>> gcRootSections;
#ifdef _WIN64
    mlir::SmallVector<PRUNTIME_FUNCTION> functionTables;
    mlir::SmallVector<std::pair<uint8_t *, uintptr_t>> readOnlySections;
#endif
};

// a library class's layout against the one the program was compiled with (ts.CheckMembers)
static void jitCheckMembers(const void *expected, const void *actual, const char *library, const char *className,
                            intptr_t expectedSize, const void *actualSize)
{
    typescript_member_table::check(expected, actual, library, className, expectedSize, actualSize);
}

// Stands in for the async runtime's GC_enable_threads when a JIT run has no TypeScriptRuntime.dll
// to provide it - see the site in runJit that decides whether to install it. Its job is to let the
// program RUN: the GC pass puts that call in every `gc` entry point, so without a definition the
// module does not materialize at all, whether or not it has an await in it.
//
// It is a stand-in, not the fix. It forwards to the collector's own GC_allow_register_threads if
// the process exports one, and does nothing if not; and it cannot do the other half at all -
// registering the pool's worker threads needs the runtime that owns those threads. A `gc` program
// awaiting in a long loop is therefore still exposed to §9.57's race in this configuration, as it
// was before any of this. Pass `--shared-libs=TypeScriptRuntime.dll` to get the real one.
//
// Resolved dynamically rather than called directly because tslang.exe does not link the collector.
static void jitEnableGCThreads()
{
    if (auto *allowRegisterThreads = llvm::sys::DynamicLibrary::SearchForAddressOfSymbol("GC_allow_register_threads"))
    {
        reinterpret_cast<void (*)()>(allowRegisterThreads)();
    }
}

// A program importing a shared library loads it and resolves its symbols through these two
// (tslang_load_library_permanently / tslang_search_for_address_of_symbol). An executable gets
// them from TypeScriptAsyncRuntime; under the JIT they are defined here, for every memory model,
// because TypeScriptRuntime is only loaded for `gc`. They go through this process's own
// DynamicLibrary, so a lookup also sees the libraries passed with `--shared-libs`.
// Whether the program the JIT runs allocates from mimalloc rather than the process heap (see the heap
// entry points below, and jitChooseHeap).
static bool jitMimalloc = false;

#ifdef _WIN32
static std::wstring jitWidePath(llvm::StringRef path);
#endif

static int jitLoadLibraryPermanently(const char *fileName)
{
#ifdef _WIN32
    // a library that keeps a heap of its own (a tslang before this one built it) would free the
    // program's mimalloc blocks on it: refused, before any of its code runs
    if (jitMimalloc && !typescript::process_heap::librarySharesHeap(jitWidePath(fileName).c_str()))
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << fileName << " does not allocate from the program's heap (a tslang before this one built it); "
            << "rebuild it, or run with --process-heap\n";
        return 1;
    }
#endif

    return llvm::sys::DynamicLibrary::LoadLibraryPermanently(fileName);
}

// A library `@dllimport("name")` names on a function: not one of tslang's, so its heap is its own affair
static int jitLoadNativeLibrary(const char *fileName)
{
    std::string error;
    if (llvm::sys::DynamicLibrary::LoadLibraryPermanently(fileName, &error))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "cannot load " << fileName << ": " << error << "\n";
        return 1;
    }

    return 0;
}

static void *jitSearchForAddressOfSymbol(const char *symbolName)
{
    return llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(symbolName);
}

// A failing `assert` in compiled code calls `_assert`, and under --emit=jit that call lands
// in whichever CRT the process resolver reaches first - ucrtbase.dll, whose report mode is
// nobody's to set from here, and which puts the failure up as a modal message box. In an
// unattended run that is not a failure but a hang: the harness waits on a window nobody is
// there to close, and a whole test tier can stall on one bad assertion. Answer the call here
// instead. The lowering passes the source position along, so this says more than the box did.
static void jitAssertFailed(const char *message, const char *file, unsigned line)
{
    // what the program printed before failing comes first, and _exit below flushes nothing
    fflush(stdout);

    if (file != nullptr && *file != '\0')
    {
        fprintf(stderr, "%s:%u: ", file, line);
    }

    fprintf(stderr, "assertion failed: %s\n", message != nullptr ? message : "assert");
    fflush(stderr);

    // not abort(): that has a dialog of its own to put up
    _exit(3);
}

#ifdef _WIN32
// The heap JIT'd code gets. A block it allocates can be freed by another module and the other way
// round - an object of a library's class under -mm=rc or -mm=own is made in the library and
// destroyed by the program, a coroutine frame comes from TypeScriptRuntime.dll - so there is one
// heap in the process (TypeScript/ProcessHeap.h), and it is the program's: tslang.exe's here.
// Exported, so the libraries the program loads - the default library's DLL, --shared-libs, a
// dynamic import, TypeScriptRuntime.dll - find it and allocate from it too
// (lib/ProcessHeapExports.inc). The program calls it by the names ProcessHeapPass gives it;
// `malloc`, `calloc`, `realloc` and `free` are bound to it as well, for whatever still calls those.
// tslang.exe's own `malloc` would not do: with the prebuilt LLVM it is rpmalloc, and a debug CRT
// keeps its blocks per copy of the CRT.
//
// It is mimalloc, as an executable tslang links allocates from (TypeScriptMimalloc), or the process
// heap: decided once, before the first library is loaded or the program's first instruction runs
// (jitChooseHeap), and never changed after - a block goes back to the heap it came from.
extern "C" __declspec(dllexport) void *__tslang_heap_malloc(size_t size)
{
    return jitMimalloc ? tslang_mi_malloc(size) : typescript::process_heap::allocate(size);
}

extern "C" __declspec(dllexport) void *__tslang_heap_calloc(size_t count, size_t size)
{
    if (!jitMimalloc)
    {
        return typescript::process_heap::allocateZeroed(count, size);
    }

    return tslang_mi_calloc(count, size);
}

extern "C" __declspec(dllexport) void *__tslang_heap_realloc(void *ptr, size_t size)
{
    if (!jitMimalloc)
    {
        return typescript::process_heap::reallocate(ptr, size);
    }

    // as the process heap's: a block resized to nothing is freed, and there is none
    return tslang_mi_realloc(ptr, size);
}

extern "C" __declspec(dllexport) void __tslang_heap_free(void *ptr)
{
    jitMimalloc ? mi_free(ptr) : typescript::process_heap::release(ptr);
}

extern "C" __declspec(dllexport) void *__tslang_heap_aligned_alloc(size_t alignment, size_t size)
{
    return jitMimalloc ? mi_malloc_aligned(size ? size : 1, alignment)
                       : typescript::process_heap::allocateAligned(alignment, size);
}

// The program's print, which a library's print() calls (TypeScriptAsyncRuntime/ProgramOutput.cpp): the `puts`
// JIT'd code is bound to (addOverride below), so a library's lines share its stdout - in order, and flushed with
// it before TerminateProcess. A library with a stdout of its own lost every line it printed here (#1997).
// Flushed with each line: a library ends the process from its own CRT (process.exit: the library's exit), which flushes
// its streams, not this stdout - console.log's lines written through here before it were lost (default library #169).
// Only a library's lines come here; the program's own print() is bound to puts.
extern "C" __declspec(dllexport) void __tslang_puts(const char *s)
{
    puts(s);
    fflush(stdout);
}

struct JitHeapFunction
{
    const char *name;
    void *address;
};

static const JitHeapFunction jitHeapFunctions[] = {
    {"malloc", (void *)&__tslang_heap_malloc},
    {"calloc", (void *)&__tslang_heap_calloc},
    {"realloc", (void *)&__tslang_heap_realloc},
    {"free", (void *)&__tslang_heap_free},
    {PROCESS_HEAP_MALLOC, (void *)&__tslang_heap_malloc},
    {PROCESS_HEAP_CALLOC, (void *)&__tslang_heap_calloc},
    {PROCESS_HEAP_REALLOC, (void *)&__tslang_heap_realloc},
    {PROCESS_HEAP_FREE, (void *)&__tslang_heap_free},
    {PROCESS_HEAP_ALIGNED_ALLOC, (void *)&__tslang_heap_aligned_alloc},
};

static std::wstring jitWidePath(llvm::StringRef path)
{
    llvm::SmallVector<llvm::UTF16, 260> wide;
    if (!llvm::convertUTF8ToUTF16String(path, wide))
    {
        return std::wstring();
    }

    // null-terminated, and the terminator is not part of the path
    return std::wstring(wide.begin(), std::find(wide.begin(), wide.end(), 0));
}
#endif

// Whether the program the JIT runs allocates from mimalloc (see jitMimalloc). Called once the
// libraries the process loads (clSharedLibs) are known, before any of them is loaded.
static void jitChooseHeap(const CompileOptions &compileOptions)
{
#ifdef _WIN32
    // Each library shares the heap unless a tslang before this one built it: then it keeps the
    // process heap, and so does the program. gc.dll allocates nothing the program frees.
    auto librariesShare = llvm::all_of(clSharedLibs, [](const std::string &libPath) {
        return llvm::sys::path::stem(libPath).equals_insensitive("gc")
            || typescript::process_heap::librarySharesHeap(jitWidePath(libPath).c_str());
    });

    jitMimalloc = !compileOptions.needsGCRuntime() && !processHeap && librariesShare;

    if (verbose && !compileOptions.needsGCRuntime())
    {
        llvm::errs() << "JIT heap: " << (jitMimalloc ? "mimalloc" : "process heap") << "\n";
    }
#endif
}

#ifndef _WIN32
// glibc's `__assert_fail`, which the lowering calls off Windows, ends in abort(). tslang's own
// crash handler takes that SIGABRT for a compiler crash and prints a "Stack dump" after the
// message. Report it as on Windows instead.
static void jitGlibcAssertFail(const char *assertion, const char *file, unsigned line, const char * /*function*/)
{
    jitAssertFailed(assertion, file, line);
}
#endif

#ifdef _WIN64
// MSVC x64 C++ EH encodes throw-site type information as image-relative offsets.
// vcruntime's _CxxThrowException recovers the base with RtlPcToFileHeader on the
// ThrowInfo pointer, which fails for JIT'd memory (it is not a loader-mapped
// image), so __CxxFrameHandler3 would resolve the throw-side RVAs against a null
// base and never match a catch clause. Raise the exception ourselves, substituting
// the image base RTDyld resolved those RVAs against.
static void jitCxxThrowException(void *exceptionObject, void *throwInfo)
{
    constexpr DWORD cxxExceptionCode = 0xE06D7363;   // 'msc' | 0xE0000000
    constexpr ULONG_PTR cxxMagicNumber = 0x19930520; // EH_MAGIC_NUMBER1

    // ThrowInfo from an AOT module (e.g. a runtime DLL) still resolves normally
    void *moduleBase = nullptr;
    if (throwInfo != nullptr)
    {
        RtlPcToFileHeader(throwInfo, &moduleBase);
    }

    // otherwise the JIT'd object the ThrowInfo is in
    if (moduleBase == nullptr)
    {
        auto address = reinterpret_cast<uint64_t>(throwInfo);
        for (auto &image : jitImages)
        {
            if (address >= image.base && address < image.end)
            {
                moduleBase = reinterpret_cast<void *>(image.base);
                break;
            }
        }
    }

    if (moduleBase == nullptr && !jitImages.empty())
    {
        moduleBase = reinterpret_cast<void *>(jitImages.front().base);
    }

    ULONG_PTR args[] = {cxxMagicNumber, reinterpret_cast<ULONG_PTR>(exceptionObject),
                        reinterpret_cast<ULONG_PTR>(throwInfo), reinterpret_cast<ULONG_PTR>(moduleBase)};
    RaiseException(cxxExceptionCode, EXCEPTION_NONCONTINUABLE, 4, args);
}

// from the statically linked vcruntime; bound into the JIT'd module as its
// exception personality so throw and catch sides use the same CRT
extern "C" EXCEPTION_DISPOSITION __CxxFrameHandler3(struct _EXCEPTION_RECORD *, void *, struct _CONTEXT *,
                                                    struct _DISPATCHER_CONTEXT *);

// The vtable of type_info (??_7type_info@@6B@), which every type descriptor a throw emits points
// at. tslang.exe links the CRT statically, so no DLL in the process exports it - only
// TypeScriptRuntime.dll, which re-exports its own copy and which the JIT loads for `gc` alone.
// Without it every rc/none/own program that throws failed to materialize. Every type_info object
// starts with this pointer, so take it from one: the static CRT's, like __CxxFrameHandler3's.
static void *jitTypeInfoVftable()
{
    return *reinterpret_cast<void *const *>(&typeid(int));
}
#endif

#ifdef _WIN32
// sprintf_s and strtod write and read a number as text (`"" + x`, parseFloat). Left to the process
// resolver they bind to another CRT DLL than tslang.exe's static UCRT: one whose `%.*e` is not
// correctly rounded and writes 3-digit exponents, so the JIT printed `155280381172789.87` where
// an executable prints `155280381172789.88` (#780). sprintf_s is inline in the UCRT headers, with
// C++ template overloads beside it: name the C one by its type.
static void *jitSprintfS()
{
    int (*sprintfS)(char *, size_t, const char *, ...) = &sprintf_s;
    return (void *)sprintfS;
}
#endif

using JitEntryThunkFn = int (*)(int, char **);

#ifdef TSLANG_DESCRIBES_UNCAUGHT
// The JIT'd functions, by where they were loaded: no module holds them, so an uncaught exception's trace
// (TypeScript/UncaughtStackTrace.h) has their names from here. No source lines: the in-memory JIT's are
// not read (--jit-native's DLL has them, from its PDB).
class JitFrameNames : public llvm::JITEventListener
{
    struct Function
    {
        uint64_t start;
        uint64_t size;
        std::string name;
    };

    std::vector<Function> functions;

    template <typename T> static bool take(llvm::Expected<T> expected, T &value)
    {
        if (!expected)
        {
            llvm::consumeError(expected.takeError());
            return false;
        }

        value = *expected;
        return true;
    }

  public:
    void notifyObjectLoaded(ObjectKey, const llvm::object::ObjectFile &object,
                            const llvm::RuntimeDyld::LoadedObjectInfo &loaded) override
    {
        for (auto &[symbol, size] : llvm::object::computeSymbolSizes(object))
        {
            llvm::object::SymbolRef::Type type;
            llvm::StringRef name;
            llvm::object::section_iterator section = object.section_end();
            uint64_t address;
            if (!take(symbol.getType(), type) || type != llvm::object::SymbolRef::ST_Function ||
                !take(symbol.getName(), name) || !take(symbol.getSection(), section) ||
                section == object.section_end() || !take(symbol.getAddress(), address) || size == 0)
            {
                continue;
            }

            if (auto load = loaded.getSectionLoadAddress(*section))
            {
                functions.push_back({load + (address - section->getAddress()), size, name.str()});
            }
        }
    }

    bool name(uintptr_t pc, typescript::UncaughtFrameName &frameName) const
    {
        for (auto &function : functions)
        {
            if (pc >= function.start && pc < function.start + function.size)
            {
                snprintf(frameName.function, sizeof(frameName.function), "%s", function.name.c_str());
                return true;
            }
        }

        return false;
    }
};

static JitFrameNames jitFrameNames;

static bool nameJitFrame(uintptr_t pc, typescript::UncaughtFrameName &name)
{
    return jitFrameNames.name(pc, name);
}

// The trace under "uncaught exception: ...": the program's frames, which end where tslang called it
static void sayUncaughtJitStack(const uintptr_t *pcs, int count)
{
    typescript::UncaughtStackOptions options;
#ifdef _WIN32
    options.host = GetModuleHandleW(nullptr);
#else
    options.host = &jitFrameNames; // the executable
#endif
    options.namer = nameJitFrame;
    typescript::sayUncaughtStack(stderr, pcs, count, options);
    fflush(stderr);
}

// An Error's `stack` below its first line, for a program the JIT runs: the default library's wrappers
// (tslang_stack_text, in its DLL or shared object) find this in tslang by name, and name the frames as the
// uncaught report does - the JIT's code by the JIT. Exported for that: tslang/CMakeLists.txt on Linux.
#ifdef _WIN32
extern "C" __declspec(dllexport) int __tslang_stack_text(const uintptr_t *pcs, int count, char *out, int size)
#else
extern "C" __attribute__((visibility("default"))) int __tslang_stack_text(const uintptr_t *pcs, int count, char *out, int size)
#endif
{
    typescript::UncaughtStackOptions options;
#ifdef _WIN32
    options.host = GetModuleHandleW(nullptr);
#else
    options.host = &jitFrameNames; // the executable
#endif
    options.namer = nameJitFrame;
    return typescript::formatErrorStack(pcs, count, out, size, options);
}
#endif

#ifdef _WIN32
// What an uncaught exception threw, said after "uncaught exception: ", or empty; and where it was thrown
static char uncaughtDescription[512];
static uintptr_t uncaughtPcs[typescript::uncaughtStackMaxFrames];
static int uncaughtPcCount;

// In the filter, while the throw is still on the stack (the first throw, for a rethrow from a `finally`)
static int noteUncaughtInJit(EXCEPTION_POINTERS *pointers)
{
    auto *thrown = typescript::uncaught_stack::thrownFrom(pointers);
    typescript::describeUncaught(thrown, uncaughtDescription, sizeof(uncaughtDescription));
    uncaughtPcCount = typescript::uncaught_stack::walk(thrown->ContextRecord, uncaughtPcs, typescript::uncaughtStackMaxFrames);
    return EXCEPTION_EXECUTE_HANDLER;
}

// so that a rethrow from a `finally` is traced from the first throw (thrownFrom)
static void noteThrowsOnce()
{
    static auto noting = (typescript::uncaught_stack::noteThrows(), true);
    (void)noting;
}
#elif defined(TSLANG_DESCRIBES_UNCAUGHT)
static std::terminate_handler runtimeTerminateHandler;

// An exception nothing in the program catches, on Linux: the C++ runtime calls std::terminate() where it was
// thrown. Said as on Windows (runJit), and the run ends with exit code 1 - not in abort(), which LLVM's crash
// handler reported as a crash of the compiler.
[[noreturn]] static void reportUncaughtInJit()
{
    char description[512];
    if (!typescript::describeCurrentException(description, sizeof(description)))
    {
        if (runtimeTerminateHandler)
        {
            runtimeTerminateHandler();
        }

        abort();
    }

    fflush(stdout);
    auto &os = llvm::WithColor::error(llvm::errs(), "tslang") << "uncaught exception";
    if (description[0])
    {
        os << ": " << description;
    }

    os << "\n";
    os.flush();

    // where the throw found no catch: still on the stack, under this handler and std::terminate()
    uintptr_t pcs[typescript::uncaughtStackMaxFrames];
    auto count = typescript::uncaught_stack::walk(pcs, typescript::uncaughtStackMaxFrames);
    sayUncaughtJitStack(pcs, count);
    _exit(1);
}
#endif

// The arguments of the program the JIT runs, as a C runtime passes them: the program (here the input
// file) first, and a null after the last
static std::vector<char *> &getProgramArgv()
{
    static auto argv = [] {
        std::vector<char *> list;
        list.push_back(const_cast<char *>(inputFilename.getValue().c_str()));
        for (auto &programArg : programArgs)
        {
            list.push_back(const_cast<char *>(programArg.c_str()));
        }

        list.push_back(nullptr);
        return list;
    }();
    return argv;
}

// The same for the default library's process.argv(), which would otherwise give tslang's own command line,
// options and all: its wrappers find this in tslang by name, from its DLL or shared object, or from the DLL
// --jit-native links. How many there are; `argv` is the program's, as `main` gets it. Exported for that:
// tslang/CMakeLists.txt on Linux.
#ifdef _WIN32
extern "C" __declspec(dllexport) int __tslang_program_arguments(const char *const **argv)
#else
extern "C" __attribute__((visibility("default"))) int __tslang_program_arguments(const char *const **argv)
#endif
{
    auto &programArgv = getProgramArgv();
    *argv = programArgv.data();
    return static_cast<int>(programArgv.size()) - 1;
}

// Calls the program's entry point; false when an exception nothing in the program catches came
// out of it. Left alone, that exception reaches LLVM's crash handler, which reports it as a crash
// of the compiler, with a stack dump and a request for a bug report. Windows only: SEH rather
// than try/catch, which is also why this is a function of its own - __try can't share one with
// C++ destructors.
static bool callEntryThunk(JitEntryThunkFn entryThunk, int argc, char **argv, int &exitCode)
{
#ifdef _WIN32
    using typescript::uncaught_stack::cxxExceptionCode;
    noteThrowsOnce();
    __try
    {
        exitCode = entryThunk(argc, argv);
        return true;
    }
    __except (GetExceptionCode() == cxxExceptionCode ? noteUncaughtInJit(GetExceptionInformation())
                                                     : EXCEPTION_CONTINUE_SEARCH)
    {
        return false;
    }
#elif defined(TSLANG_DESCRIBES_UNCAUGHT)
    runtimeTerminateHandler = std::set_terminate(reportUncaughtInJit);
    exitCode = entryThunk(argc, argv);
    std::set_terminate(runtimeTerminateHandler);
    return true;
#else
    exitCode = entryThunk(argc, argv);
    return true;
#endif
}

// The entry point keeps whatever signature its TS declaration lowered to - `void @main()`,
// `double @main()`, `i32 @main(i32, ptr)`, ... - and calling it through a C++ function
// pointer of the wrong type reads garbage arguments. So give the JIT one signature to call, the C
// entry point's, and let this thunk adapt it in IR, where the entry's own types are known: `argc`
// converted to the first parameter's type, `argv` as it is for a second parameter that is a
// pointer, and the result converted to the exit code. A `Ref<string>` second parameter is C's
// `char **`; a `string[]` one is not supported (it is an array header, not C's
// `char **`). LowerToAffineLoops has already refused any other shape of `main`, with a source location; this still checks, for an entry picked with `-e`.
// The image's first byte is code (JitSectionMemoryManager, 4), and the first function of a JIT'd
// object is laid out there, at RVA 0. RVA 0 is the MSVC C++ EH encoding's "none" in a code field too:
// a CatchableType's copy function. A catch of a thrown number into `any` goes through such a function
// (the box thunk), and where it was the object's first, the runtime read "no copy function" and
// copied the number's bytes into the catch variable as if they were a box - which the clause's
// release of its caught value then followed. A function that nothing names takes that byte instead.
void addJitImageStart(llvm::Module &llvmModule)
{
#ifdef _WIN64
    auto &context = llvmModule.getContext();
    auto *imageStart = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getVoidTy(context), false),
                                              llvm::Function::InternalLinkage, "__tslang_jit_image_start", llvmModule);
    imageStart->addFnAttr(llvm::Attribute::NoUnwind);
    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", imageStart));
    builder.CreateRetVoid();
    imageStart->removeFromParent();
    llvmModule.getFunctionList().push_front(imageStart);
    llvm::appendToCompilerUsed(llvmModule, {imageStart});
#endif
}

llvm::Error addEntryThunk(llvm::Module &llvmModule, llvm::StringRef entryName)
{
    auto *entry = llvmModule.getFunction(entryName);
    if (!entry)
    {
        return llvm::createStringError("entry point '" + entryName + "' not found");
    }

    auto unsupported = [&]() {
        return llvm::createStringError("entry point '" + entryName +
                                       "' must be '(argc?: i32 | number, argv?: Ref<string>) => void | i32 | number'");
    };

    auto &context = llvmModule.getContext();
    auto *i32Type = llvm::Type::getInt32Ty(context);
    auto *thunk = llvm::Function::Create(
        llvm::FunctionType::get(i32Type, {i32Type, llvm::PointerType::getUnqual(context)}, false),
        llvm::Function::ExternalLinkage, JIT_ENTRY_THUNK_NAME, llvmModule);
    // the entry may throw through it; Win64 can only unwind a frame it has unwind info for
    thunk->setUWTableKind(llvm::UWTableKind::Async);

    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", thunk));
    auto *argc = thunk->getArg(0);
    auto *argv = thunk->getArg(1);

    auto *entryType = entry->getFunctionType();
    if (entryType->getNumParams() > 2)
    {
        thunk->eraseFromParent();
        return unsupported();
    }

    llvm::SmallVector<llvm::Value *> args;
    for (auto [index, paramType] : llvm::enumerate(entryType->params()))
    {
        if (index == 0 && paramType->isIntegerTy())
        {
            args.push_back(builder.CreateSExtOrTrunc(argc, paramType));
        }
        else if (index == 0 && paramType->isFloatingPointTy())
        {
            args.push_back(builder.CreateSIToFP(argc, paramType));
        }
        else if (index == 1 && paramType->isPointerTy())
        {
            // the C `char **` as it is
            args.push_back(argv);
        }
        else
        {
            thunk->eraseFromParent();
            return unsupported();
        }
    }

    auto *call = builder.CreateCall(entryType, entry, args);
    call->setCallingConv(entry->getCallingConv());

    auto *resultType = entryType->getReturnType();
    if (resultType->isVoidTy())
    {
        builder.CreateRet(builder.getInt32(0));
    }
    else if (resultType->isIntegerTy())
    {
        builder.CreateRet(builder.CreateSExtOrTrunc(call, i32Type));
    }
    else if (resultType->isFloatingPointTy())
    {
        builder.CreateRet(builder.CreateFPToSI(call, i32Type));
    }
    else
    {
        thunk->eraseFromParent();
        return unsupported();
    }

    return llvm::Error::success();
}


// tslang.exe is an x64 process: it cannot execute i386 or wasm code in-process. Refused up front
// rather than left to LLJIT, whose failure for this is a relocation or "symbol not found" error
// deep in the session that never mentions the triple as the cause.
static bool checkInProcessJit(CompileOptions &compileOptions)
{
    if (!compileOptions.targetInfo.supportsInProcessJit)
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << "--emit=jit runs the code in this process, which is "
            << llvm::sys::getDefaultTargetTriple() << ", so it cannot run code built for "
            << compileOptions.moduleTargetTriple
            << ". Build it instead with --emit=exe or --emit=obj.\n";
        return false;
    }

    return true;
}

// The libraries the program runs against - the default library, the GC runtime - added to
// --shared-libs, and on Windows the CRT entry points bound to this process's own CRT. A
// `nativeImage` (--jit-native) links both in itself, the static default library and the async
// runtime, so neither DLL is loaded: they would be a second copy of each in the process.
static int prepareJitProcess(CompileOptions &compileOptions, bool nativeImage)
{
    // If shared library implements custom mlir-runner library init and destroy
    // functions, we'll use them to register the library with the execution
    // engine. Otherwise we'll pass library directly to the execution engine.
    std::string defaultLibFile;
    if (!compileOptions.noDefaultLib && !nativeImage)
    {
        // per-build subfolder (debug/release) must match the JIT compilation mode.
        // Keyed on --di (generate debug info): with debug info use the debug lib.
        // ...and per memory model, for the same reason the linker path is: the default lib
        // allocates the way the model it was built for allocates. See getDefaultLibSubDir.
        defaultLibFile = getDefaultLibBinary(/*shared=*/true, compileOptions,
                                                  llvm::Triple(llvm::Triple::normalize(llvm::sys::getDefaultTargetTriple()))); // JIT is host-only

        // Named here rather than left to the loader, for the reason exe.cpp checks the link
        // directory: a model that has not been built otherwise surfaces as the platform's
        // "module could not be found", which says nothing about which model is missing. No
        // fallback to another model's build - the wrong one loads and then misbehaves at run
        // time, which is far harder to diagnose than a file that is not there.
        if (!defaultLibFile.empty() && !llvm::sys::fs::exists(defaultLibFile))
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << "no default library built for -mm=" << memoryModelName(compileOptions.memoryModel)
                << ": " << defaultLibFile << " does not exist. Build it (see the default-lib build "
                << "scripts), or compile with --no-default-lib.\n";
            return -1;
        }

#ifdef WIN32
        // A default library built before it linked gc.dll carries a collector of its own, next to
        // the one TypeScriptRuntime.dll takes from gc.dll, and frees the strings it hands this
        // program. See docs/single-gc-collector-design.md.
        if (compileOptions.needsGCRuntime() && Dump::containsGarbageCollector(defaultLibFile))
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << defaultLibFile << " links its own garbage collector (the static gc.lib), so this "
                << "process would have two and one frees what the other holds. Rebuild the default "
                << "library: its DLL has to link gc.dll.\n";
            return -1;
        }
#endif
    }

    // add default libs in case they are not part of options
#ifdef WIN32
#define LIB_NAME ""
#define LIB_EXT "dll"
#else
#define LIB_NAME "lib"
#define LIB_EXT "so"
#endif
    // Only locate a GC runtime when the user has not already supplied one via
    // --shared-libs: loading a second TypeScriptRuntime copy from a different path
    // (e.g. TSLANG_LIB_PATH) creates two independent GC instances, so roots
    // registered in one are invisible to collections running in the other and
    // GC-heap pointers cross between the two heaps.
    auto hasTypeScriptRuntime = llvm::any_of(clSharedLibs, [](const std::string &libPath) {
        return llvm::sys::path::stem(libPath).contains_insensitive("TypeScriptRuntime");
    });

    // ...and under the other models too, when it is there: it holds the async runtime (mlirAsyncRuntime*), which a
    // program's async functions call, and nothing else in the process gives them ("Symbols not found:
    // mlirAsyncRuntimeExecute", #2071). The tests' runner always passes it, for every model. Not found, a program
    // without async runs as before
    auto optionalRuntime = !compileOptions.needsGCRuntime();
    if (!hasTypeScriptRuntime && !nativeImage)
    {
        // --tslang-lib-path (TSLANG_LIB_PATH), then ../lib and the current folder, then beside
        // tslang itself: its own folder - where the release package puts it, and the Windows build
        // its bin folder - and ../lib, where the Linux build does. A run started from a project
        // folder finds it only there.
        llvm::SmallString<256> exeDir(getExecutablePath("tslang"));
        llvm::sys::path::remove_filename(exeDir);
        llvm::SmallString<256> exeRuntimePath(exeDir);
        llvm::sys::path::append(exeRuntimePath, LIB_NAME "TypeScriptRuntime." LIB_EXT);
        llvm::SmallString<256> exeLibRuntimePath(exeDir);
        llvm::sys::path::append(exeLibRuntimePath, "..", "lib", LIB_NAME "TypeScriptRuntime." LIB_EXT);

        std::string runtimePath;
        for (auto candidate : {mergeWithDefaultLibPath(getTslangLibPath(), LIB_NAME "TypeScriptRuntime." LIB_EXT),
                               std::string("../lib/" LIB_NAME "TypeScriptRuntime." LIB_EXT),
                               std::string(LIB_NAME "TypeScriptRuntime." LIB_EXT),
                               exeRuntimePath.str().str(),
                               exeLibRuntimePath.str().str()})
        {
            runtimePath = makeAbsolutePath(candidate);
            if (!runtimePath.empty())
            {
                break;
            }
        }

        // Not left to fail later: the default library and the program call GC_malloc & co., and
        // with no runtime loaded that surfaces as an unresolved symbol (on Linux a "symbol lookup
        // error" from the loader in the middle of the run) that never names the missing file.
        if (runtimePath.empty() && !optionalRuntime)
        {
            llvm::WithColor::error(llvm::errs(), "tslang")
                << "-mm=gc needs the GC runtime, " LIB_NAME "TypeScriptRuntime." LIB_EXT ", and it is not "
                << "next to tslang, in the current folder or in --tslang-lib-path. Pass its folder with "
                << "--tslang-lib-path, or the file with --shared-libs.\n";
            return -1;
        }

        if (!runtimePath.empty())
        {
            clSharedLibs.push_back(runtimePath);
        }
    }

    // After the runtime: on Linux the default library leaves GC_* undefined and takes them from
    // the process (a collector of its own would be a second one), so they have to be loaded
    // before it is, or dlopen fails on GC_malloc. A runtime passed with --shared-libs is
    // already ahead of it.
    if (!defaultLibFile.empty())
    {
        clSharedLibs.push_back(defaultLibFile);
    }

#ifdef _WIN32
    // tslang.exe links the CRT statically (/MT[d]), so its libc symbols are not in
    // any DLL export table. The JIT's process-symbol resolver would otherwise bind
    // libc calls (puts/printf/malloc/...) to a *different* CRT instance loaded as a
    // DLL (ucrtbase.dll), giving JIT'd code a separate stdout buffer and heap from
    // tslang.exe. That mismatch loses output and corrupts state on teardown.
    //
    // Add our own CRT entry points to the process symbol table *before* creating
    // the engine: the JIT's GetForCurrentProcess generator consults this table
    // (SearchForAddressOfSymbol checks explicitly-added symbols first) only for
    // unresolved symbols, so it overrides ucrtbase without an ORC JITDylib
    // "duplicate definition" conflict, and it is in place before create() eagerly
    // materializes any global constructors that reference these symbols.
    {
        auto addSym = [](const char *name, void *addr) {
            llvm::sys::DynamicLibrary::AddSymbol(name, addr);
        };
        addSym("puts", (void*)&puts);
        addSym("printf", (void*)&printf);
        for (auto &function : jitHeapFunctions)
        {
            addSym(function.name, function.address);
        }
        addSym("memset", (void*)&memset);
        addSym("memcpy", (void*)&memcpy);
        // two strings of one length (LLVMCodeHelperBase::StringsEqual)
        addSym("memcmp", (void*)&memcmp);
#ifdef _WIN32
        // the bounded copy a Windows target emits (LLVMCodeHelperBase::MemoryCopy)
        addSym("memcpy_s", (void*)&memcpy_s);
        // number to string (ConvertLogic) and parseFloat; see jitSprintfS
        addSym("sprintf_s", jitSprintfS());
        addSym("strtod", (void*)&strtod);
#endif
        addSym("fflush", (void*)&fflush);
        // see jitAssertFailed above: bound to ucrtbase this is a modal message box, which an
        // unattended run cannot answer
        addSym("_assert", (void*)&jitAssertFailed);
#ifdef _WIN64
        // C++ EH: bind the JIT'd module's personality to our static CRT and route
        // throws through the shim that fixes up the throw-site image base (see
        // jitCxxThrowException above).
        addSym("__CxxFrameHandler3", (void *)&__CxxFrameHandler3);
        addSym("_CxxThrowException", (void *)&jitCxxThrowException);
        addSym("??_7type_info@@6B@", jitTypeInfoVftable());
#endif
    }
#endif

    return 0;
}

// Load the shared libraries into the process; the JIT resolves external symbols from their
// export tables via the current-process generator (see createJit).
static int loadJitSharedLibraries(bool &needsGCEnableThreadsStandIn)
{
    for (auto &libPathStr : clSharedLibs)
    {
        std::string errMsg;
        llvm::sys::DynamicLibrary::getPermanentLibrary(libPathStr.c_str(), &errMsg);
        if (!errMsg.empty())
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "Loading error lib: " << libPathStr << " error: " << errMsg << "\n";
            return -1;
        }
    }

    // Under `-mm=gc` the GC pass puts a `GC_enable_threads` call in the entry point, next to
    // GC_init: the async runtime resumes coroutines on a thread pool, and the collector must be
    // told it is multi-threaded before that (see AsyncGCThreads.h). The runtime that defines it is
    // TypeScriptRuntime.dll, which a JIT run only has if it was passed with `--shared-libs` - and
    // without it EVERY `gc` program fails to materialize, async or not, because the call is in
    // main. So stand the symbol in when nothing else provides it.
    //
    // Asked here, after the shared libraries are loaded and before anything is defined, because
    // the answer decides whether to shadow a real definition: SearchForAddressOfSymbol sees the
    // export tables of everything loaded so far, which is exactly what the JIT's process generator
    // will see.
    needsGCEnableThreadsStandIn =
        llvm::sys::DynamicLibrary::SearchForAddressOfSymbol("GC_enable_threads") == nullptr;

    return 0;
}

// The host's target machine builder, at the optimization level asked for; the JIT and the JIT
// cache compile with it, so a cached object is what the JIT itself would have made.
llvm::Expected<llvm::orc::JITTargetMachineBuilder> getJitTargetMachineBuilder()
{
    auto tmBuilderOrError = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!tmBuilderOrError)
    {
        return tmBuilderOrError.takeError();
    }

    // Unoptimized as an object file is (obj.cpp): left alone, the builder's own default optimized the
    // machine code of an --opt_level=0 / --di run. Its block placement then put part of a Win64 catch
    // funclet (a rethrow) ahead of the funclet's entry, inside its parent's range, and the rethrow
    // went uncaught (00using_dispose_throws.ts, a `using` in a `for`).
    tmBuilderOrError->setCodeGenOptLevel(enableOpt.getValue() ? (llvm::CodeGenOptLevel) optLevel.getValue()
                                                              : llvm::CodeGenOptLevel::None);

    return tmBuilderOrError;
}

// Our own LLJIT instead of mlir::ExecutionEngine — the stock engine hard-codes a plain
// SectionMemoryManager, which neither registers GC roots for JIT'd globals nor Win64 unwind info
// (see JitSectionMemoryManager). Symbols the program does not define come from this process.
static std::unique_ptr<llvm::orc::LLJIT> createJit(llvm::orc::JITTargetMachineBuilder tmBuilder, bool needsGCEnableThreadsStandIn)
{
    auto targetTriple = tmBuilder.getTargetTriple();
    auto maybeJit =
        llvm::orc::LLJITBuilder()
            .setJITTargetMachineBuilder(std::move(tmBuilder))
            .setObjectLinkingLayerCreator(
                [targetTriple](llvm::orc::ExecutionSession &session, llvm::jitlink::JITLinkMemoryManager &memoryManager)
                    -> llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>> {
                    auto objectLayer = std::make_unique<llvm::orc::RTDyldObjectLinkingLayer>(
                        session, [](const llvm::MemoryBuffer &) { return std::make_unique<JitSectionMemoryManager>(); });

#ifdef TSLANG_DESCRIBES_UNCAUGHT
                    objectLayer->registerJITEventListener(jitFrameNames);
#endif
                    if (!enableOpt.getValue())
                    {
                        if (auto *gdbListener = llvm::JITEventListener::createGDBRegistrationListener())
                        {
                            objectLayer->registerJITEventListener(*gdbListener);
                        }
                    }

                    // COFF format binaries (Windows) need special handling to deal
                    // with exported symbol visibility (cf mlir::ExecutionEngine)
                    if (targetTriple.isOSBinFormatCOFF())
                    {
                        objectLayer->setOverrideObjectFlagsWithResponsibilityFlags(true);
                        objectLayer->setAutoClaimResponsibilityForObjectSymbols(true);
                    }

                    return objectLayer;
                })
            .create();
    if (!maybeJit)
    {
        auto err = maybeJit.takeError();
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to construct the JIT engine, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return nullptr;
    }

    auto jit = std::move(maybeJit.get());

    // Resolve symbols from the current process, including the loaded shared
    // libraries and the AddSymbol overrides above.
    auto generator = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(jit->getDataLayout().getGlobalPrefix());
    if (!generator)
    {
        auto err = generator.takeError();
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to create a process symbol generator, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return nullptr;
    }

    jit->getMainJITDylib().addGenerator(std::move(*generator));

    // Definitions win over the generator, so these also shadow TypeScriptRuntime's copies
    {
        llvm::orc::MangleAndInterner interner(jit->getExecutionSession(), jit->getDataLayout());
        llvm::orc::SymbolMap dynamicLibrarySymbols;
        dynamicLibrarySymbols[interner("tslang_load_library_permanently")] = {
            llvm::orc::ExecutorAddr::fromPtr(&jitLoadLibraryPermanently), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("tslang_load_native_library")] = {
            llvm::orc::ExecutorAddr::fromPtr(&jitLoadNativeLibrary), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("tslang_search_for_address_of_symbol")] = {
            llvm::orc::ExecutorAddr::fromPtr(&jitSearchForAddressOfSymbol), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("tslang_check_members")] = {
            llvm::orc::ExecutorAddr::fromPtr(&jitCheckMembers), llvm::JITSymbolFlags::Exported};
        // gpuLaunch's runtime (lib/TypeScriptAsyncRuntime/GpuRuntime.c, compiled into tslang as well): an
        // executable links it from TypeScriptAsyncRuntime, which the JIT does not load
        dynamicLibrarySymbols[interner("__tslang_gpu_run")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_run), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_batch_begin")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_batch_begin), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_batch_end")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_batch_end), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_launches_begin")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_launches_begin), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_launches_end")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_launches_end), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_cpu_only")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_cpu_only), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_new")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_new), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_read")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_read), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_write")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_write), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_write_part")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_write_part), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_free")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_free), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_back")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_back), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_length")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_length), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_past_end")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_past_end), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_print_to")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_print_to), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_seed")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_seed), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_sync")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_sync), llvm::JITSymbolFlags::Exported};
        // (-mm=rc's and -mm=own's, a class's: on Linux the JIT finds only the runtime's functions named here)
        dynamicLibrarySymbols[interner("__tslang_gpu_array_counted_alloc")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_counted_alloc), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_permute")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_permute), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_array_release")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_array_release), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_class")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_class), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_counted")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_counted), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_field")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_field), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_freeing")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_freeing), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_hold")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_hold), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_keep")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_keep), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_own")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_own), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_new")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_new), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_length")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_length), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_view")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_view), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_read")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_read), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_write")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_write), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_write_part")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_write_part), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_free")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_free), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_counted_alloc")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_counted_alloc), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_array_release")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_array_release), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_matmul")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_matmul), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_begin")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_begin), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_input")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_input), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_end")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_end), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_output")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_output), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_window")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_window), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_mask")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_mask), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_stride")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_stride), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_gather")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_gather), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_gather_int")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_gather_int), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_gather_number")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_gather_number), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_mask_int")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_mask_int), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_mask_number")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_mask_number), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_values")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_values), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_value")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_value), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_elements")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_elements), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_element")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_element), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_run_number")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_run_number), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_group_begin")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_group_begin), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_npu_group_end")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_npu_group_end), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_clock")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_clock), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__tslang_gpu_vtables_to")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_gpu_vtables_to), llvm::JITSymbolFlags::Exported};
        // a Float16Array's element read and write: an executable links them from TypeScriptAsyncRuntime, and
        // TypeScriptRuntime.dll, which exports them too, is loaded for gc alone
        dynamicLibrarySymbols[interner("__tslang_share_function_adapters")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__tslang_share_function_adapters), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__truncsfhf2")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__truncsfhf2), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__truncdfhf2")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__truncdfhf2), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__extendhfsf2")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__extendhfsf2), llvm::JITSymbolFlags::Exported};
        dynamicLibrarySymbols[interner("__extendhfdf2")] = {
            llvm::orc::ExecutorAddr::fromPtr(&__extendhfdf2), llvm::JITSymbolFlags::Exported};
        if (auto err = jit->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(dynamicLibrarySymbols))))
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to define the shared library loader, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return nullptr;
        }
    }

#ifdef _WIN32
    // Bind CRT entry points to tslang.exe's static CRT (/MT[d]) explicitly: the
    // process generator above resolves from DLL export tables only, so without
    // these definitions the JIT'd code would bind to ucrtbase.dll — a different
    // CRT instance with its own stdout buffers and heap. JITDylib definitions
    // take precedence over generators, making the binding deterministic.
    {
        llvm::orc::MangleAndInterner interner(jit->getExecutionSession(), jit->getDataLayout());
        llvm::orc::SymbolMap crtOverrides;
        auto addOverride = [&](const char *name, void *addr) {
            crtOverrides[interner(name)] = {llvm::orc::ExecutorAddr::fromPtr(addr), llvm::JITSymbolFlags::Exported};
        };
        addOverride("puts", (void *)&puts);
        addOverride("printf", (void *)&printf);
        for (auto &function : jitHeapFunctions)
        {
            addOverride(function.name, function.address);
        }
        addOverride("memset", (void *)&memset);
        addOverride("memcpy", (void *)&memcpy);
        addOverride("memcmp", (void *)&memcmp);
#ifdef _WIN32
        addOverride("memcpy_s", (void *)&memcpy_s);
        // see jitSprintfS
        addOverride("sprintf_s", jitSprintfS());
        addOverride("strtod", (void *)&strtod);
#endif
        addOverride("fflush", (void *)&fflush);
        // see jitAssertFailed above: bound to ucrtbase this is a modal message box, which an
        // unattended run cannot answer
        addOverride("_assert", (void *)&jitAssertFailed);
#ifdef _WIN64
        // C++ EH: same-CRT personality, and throws routed through the shim that
        // fixes up the throw-site image base (see jitCxxThrowException above)
        addOverride("__CxxFrameHandler3", (void *)&__CxxFrameHandler3);
        addOverride("_CxxThrowException", (void *)&jitCxxThrowException);
        // see jitTypeInfoVftable above
        addOverride("??_7type_info@@6B@", jitTypeInfoVftable());
#endif
        // The stand-in decided above. It goes here rather than through
        // DynamicLibrary::AddSymbol because the process generator resolves from export tables
        // only - an explicitly added symbol is found by SearchForAddressOfSymbol but not by the
        // generator, which is why adding it there looked right and changed nothing.
        if (needsGCEnableThreadsStandIn)
        {
            addOverride("GC_enable_threads", (void *)&jitEnableGCThreads);
        }

        if (auto err = jit->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(crtOverrides))))
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to define CRT overrides, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return nullptr;
        }
    }
#else
    // see jitGlibcAssertFail above
    {
        llvm::orc::MangleAndInterner interner(jit->getExecutionSession(), jit->getDataLayout());
        llvm::orc::SymbolMap assertOverrides;
        assertOverrides[interner("__assert_fail")] = {
            llvm::orc::ExecutorAddr::fromPtr(&jitGlibcAssertFail), llvm::JITSymbolFlags::Exported};
        if (auto err = jit->getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(assertOverrides))))
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to define the assert handler, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return nullptr;
        }
    }
#endif

    return jit;
}

// The address of a symbol of the program, or null once it has said why there is none.
using ProgramSymbolLookup = llvm::function_ref<void *(llvm::StringRef)>;

// Runs the program: the objects' own initializers (`initFunctions`, in the order given - an
// imported module's before its importer's), the program's `__mlir_gctors` if it has one, then the
// entry point. `flushProgram`, if given, flushes a C runtime the program has to itself
// (--jit-native), before anything after the program writes.
static int runProgram(ProgramSymbolLookup lookup, llvm::ArrayRef<std::string> initFunctions, bool hasGCtorsMethod,
                      void (*flushProgram)())
{
    auto invoke = [&](llvm::StringRef name) {
        auto *address = lookup(name);
        if (!address)
        {
            return -1;
        }

        reinterpret_cast<void (*)()>(address)();
        return 0;
    };

    for (auto &initFunction : initFunctions)
    {
        if (invoke(initFunction) != 0)
        {
            return -1;
        }
    }

    if (hasGCtorsMethod && invoke(MLIR_GCTORS) != 0)
    {
        return -1;
    }

    auto *entryThunk = lookup(JIT_ENTRY_THUNK_NAME);
    if (!entryThunk)
    {
        return -1;
    }

    auto &programArgv = getProgramArgv();
    auto programArgc = static_cast<int>(programArgv.size()) - 1;

    auto exitCode = 0;
    auto finished = callEntryThunk(reinterpret_cast<JitEntryThunkFn>(entryThunk), programArgc, programArgv.data(), exitCode);
    if (flushProgram)
    {
        flushProgram();
    }

    // gpuLaunch's launches still running finish, and a kernel's error is reported (GpuRuntime.c): the process
    // ends below with no exit handlers run
    if (__tslang_gpu_finish() != 0 && exitCode == 0)
    {
        exitCode = 1;
    }

    if (!finished)
    {
        fflush(stdout);
        auto &os = llvm::WithColor::error(llvm::errs(), "tslang") << "uncaught exception";
#ifdef _WIN32
        if (uncaughtDescription[0])
        {
            os << ": " << uncaughtDescription;
        }
#endif
        os << "\n";
        os.flush();
#ifdef _WIN32
        sayUncaughtJitStack(uncaughtPcs, uncaughtPcCount);
#endif
        exitCode = 1;
    }

    // The JIT program has finished. On Windows/COFF the MLIR/ORC LLJIT platform
    // registers process-level atexit glue that faults during teardown (exception
    // 0x80000003), so the normal CRT exit path crashes after a successful run.
    // ExitProcess is not safe either: it runs DLL_PROCESS_DETACH, and
    // TypeScriptRuntime.dll's static AsyncRuntime destructor then waits on its
    // thread pool whose worker threads ExitProcess has already terminated,
    // deadlocking forever when async work is still pending. TerminateProcess
    // skips all teardown, so nothing can crash or deadlock — but it also skips
    // the detach-time stdio flush, so flush every CRT the JIT'd code may have
    // bound to (ucrtbase buffers its streams separately from our static CRT).
    fflush(stdout);
    fflush(stderr);
#ifdef _WIN32
    #if _DEBUG
    for (auto crtName : {"ucrtbase.dll", "ucrtbased.dll"})
    {
        if (HMODULE crt = GetModuleHandleA(crtName))
        {
            if (auto crtFflush = (int(__cdecl *)(FILE *))GetProcAddress(crt, "fflush"))
            {
                crtFflush(nullptr); // fflush(NULL) flushes all of that CRT's output streams
            }
        }
    }
    #endif

    // Must stay unconditional: without it release builds crash (0xC0000005) or
    // deadlock in teardown after async tests — the AsyncRuntime static destructor
    // waits on thread-pool workers during DLL_PROCESS_DETACH (see above).
    TerminateProcess(GetCurrentProcess(), exitCode);
#endif
    return exitCode;
}

// The JIT, kept until the process is gone. Its code may still run once the program has returned: a worker of the async
// runtime ends the coroutine whose result the program had, or does a task nobody awaits, and the process waits for both
// in the runtime's destructor, among the exit handlers. Destroyed before that, the code went from under the worker
// (Linux: a segmentation fault after the program's last line, now and then). A compiled program's code stays too.
static llvm::orc::LLJIT &keepJit(std::unique_ptr<llvm::orc::LLJIT> jit)
{
    // (a static that is never deleted, not a leak: it can still be reached)
    static llvm::orc::LLJIT *kept = nullptr;
    kept = jit.release();
    return *kept;
}

// Runs what was added to the JIT: the platform initializers, then the program (runProgram).
static int runJitProgram(llvm::orc::LLJIT &jit, llvm::ArrayRef<std::string> initFunctions, bool hasGCtorsMethod)
{
    // --mlir-timing: what compiling took, before the program's own time begins
    reportCompileTiming();

    // run platform initializers (llvm.global_ctors etc.)
    if (auto err = jit.initialize(jit.getMainJITDylib()))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "JIT initialization failed, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return -1;
    }

    auto lookup = [&](llvm::StringRef name) -> void * {
        auto sym = jit.lookup(name);
        if (!sym)
        {
            // Streaming an Error only logs it - the payload survives, and ~Error then trips
            // fatalUncheckedError, turning a plain "no such symbol" into an abort with a crash
            // backtrace wherever LLVM_ENABLE_ABI_BREAKING_CHECKS is on (i.e. debug builds).
            // consumeError takes the payload; the message itself is unchanged.
            auto err = sym.takeError();
            llvm::WithColor::error(llvm::errs(), "tslang") << "JIT invocation failed, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return nullptr;
        }

        return sym->toPtr<void *>();
    };

    return runProgram(lookup, initFunctions, hasGCtorsMethod, nullptr);
}

#ifdef _WIN32
// --jit-native: the DLL linkJitUnits linked, loaded by the system loader - which registers its
// unwind info and tells a debugger about it, PDB and all - then the program run as runJitProgram
// runs it. The DLL's own dependencies are found beside it (gc.dll, which the link copies there) or
// are loaded already (--shared-libs, by loadJitSharedLibraries): a module of that name already
// loaded is the one the loader binds to.
static int runNativeProgram(const std::string &dllPath, llvm::ArrayRef<std::string> initFunctions, bool hasGCtorsMethod)
{
    // a full path, as LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR asks for: the cache folder is made absolute
    llvm::SmallVector<llvm::UTF16, 256> widePath;
    if (!llvm::convertUTF8ToUTF16String(dllPath, widePath))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "--jit-native: '" << dllPath << "' is not a path Windows can load\n";
        return -1;
    }

    widePath.push_back(0);
    auto module = LoadLibraryExW(reinterpret_cast<const wchar_t *>(widePath.data()), nullptr,
                                 LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!module)
    {
        llvm::WithColor::error(llvm::errs(), "tslang")
            << "--jit-native: could not load '" << dllPath << "' (Windows error " << GetLastError() << ")\n";
        return -1;
    }

    auto lookup = [&](llvm::StringRef name) -> void * {
        auto *address = reinterpret_cast<void *>(GetProcAddress(module, name.str().c_str()));
        if (!address)
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "--jit-native: '" << dllPath << "' does not export '" << name << "'\n";
        }

        return address;
    };

    auto *init = lookup(JIT_NATIVE_INIT_NAME);
    auto *flush = lookup(JIT_NATIVE_FLUSH_NAME);
    if (!init || !flush)
    {
        return -1;
    }

    reinterpret_cast<void (*)()>(init)();
    return runProgram(lookup, initFunctions, hasGCtorsMethod, reinterpret_cast<void (*)()>(flush));
}
#endif

int runJit(int argc, char **argv, mlir::ModuleOp module, CompileOptions &compileOptions)
{
    if (!checkInProcessJit(compileOptions))
    {
        return -1;
    }

    // to avoid false positive memory leak reports in release builds
    // Print a stack trace if we signal out.
    llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);

    llvm::PrettyStackTraceProgram X(argc, argv);
    llvm::setBugReportMsg("PLEASE submit a bug report to https://github.com/ASDAlexander77/TypeScriptCompiler/issues and include the crash backtrace.");

    llvm::llvm_shutdown_obj Y; // Call llvm_shutdown() on exit.

    // No leaks until here

    registerMLIRDialects(module);

    // Initialize LLVM targets.
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    if (auto result = prepareJitProcess(compileOptions, /*nativeImage=*/false))
    {
        return result;
    }

    jitChooseHeap(compileOptions);

    // An error of the backend, an instruction the assembler does not know, say: an object is made all the same (#2633).
    // Static: the JIT is kept until the process is gone (keepJit), and the module's context with it
    static bool hasBackendError = false;

    if (dumpObjectFile)
    {
        // Compile-and-dump only, no execution: the stock MLIR engine is enough.
        mlir::SmallVector<mlir::StringRef> sharedLibPaths;
        sharedLibPaths.append(begin(clSharedLibs), end(clSharedLibs));

        // The engine makes its own machine for the host; the optimizer is given one like it, so
        // its cost model is the host's too. With none it builds a machine from -mcpu/-mattr.
        std::unique_ptr<llvm::TargetMachine> dumpTargetMachine;
        if (auto tmBuilderOrError = getJitTargetMachineBuilder())
        {
            if (auto tmOrError = tmBuilderOrError->createTargetMachine())
            {
                dumpTargetMachine = std::move(*tmOrError);
            }
            else
            {
                llvm::consumeError(tmOrError.takeError());
            }
        }
        else
        {
            llvm::consumeError(tmBuilderOrError.takeError());
        }

        // the engine's transformer is a function_ref: the function it names has to outlive the engine's create, not
        // only this statement (a temporary crashed every --dump-object-file run, TSLANG_ISSUES 272)
        auto dumpTransformer = getTransformer(enableOpt, optLevel, sizeLevel, compileOptions, dumpTargetMachine.get());
        mlir::ExecutionEngineOptions engineOptions;
        auto dumpModuleBuilder = [](mlir::Operation *op, llvm::LLVMContext &context) {
            context.setDiagnosticHandler(std::make_unique<LLCDiagnosticHandler>(&hasBackendError, llvm::errs()));
            return mlir::translateModuleToLLVMIR(op, context);
        };
        engineOptions.llvmModuleBuilder = dumpModuleBuilder;
        engineOptions.transformer = dumpTransformer;
        engineOptions.enableObjectDump = true;
        engineOptions.enableGDBNotificationListener = !enableOpt;
        engineOptions.sharedLibPaths = sharedLibPaths;
        // as getJitTargetMachineBuilder: the object dumped is the one a run makes
        engineOptions.jitCodeGenOptLevel =
            enableOpt.getValue() ? (llvm::CodeGenOptLevel) optLevel.getValue() : llvm::CodeGenOptLevel::None;

        auto maybeEngine = mlir::ExecutionEngine::create(module, engineOptions);
        if (!maybeEngine)
        {
            auto err = maybeEngine.takeError();
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to construct an execution engine, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return -1;
        }
        auto &engine = maybeEngine.get();

        auto expectedFPtr = engine->lookup(mainFuncName);
        if (!expectedFPtr)
        {
            auto err = expectedFPtr.takeError();
            llvm::WithColor::error(llvm::errs(), "tslang") << err;
            llvm::consumeError(std::move(err));
            return -1;
        }

        // (the lookup compiled the module)
        if (hasBackendError)
        {
            return -1;
        }

        llvm::Triple TheTriple;
        std::string targetTriple = llvm::sys::getDefaultTargetTriple();
        if (!TargetTriple.empty())
        {
            targetTriple = llvm::Triple::normalize(TargetTriple);
        }

        TheTriple = llvm::Triple(targetTriple);

        engine->dumpToObjectFile(
            objectFilename.empty()
                ? inputFilename + ((TheTriple.getOS() == llvm::Triple::Win32) ? ".obj" : ".o")
                : objectFilename);

        return 0;
    }

    auto needsGCEnableThreadsStandIn = false;
    if (auto result = loadJitSharedLibraries(needsGCEnableThreadsStandIn))
    {
        return result;
    }

    auto llvmContext = std::make_unique<llvm::LLVMContext>();
    llvmContext->setDiagnosticHandler(std::make_unique<LLCDiagnosticHandler>(&hasBackendError, llvm::errs()));
    auto translationTiming = compileTiming().nest("Translation to LLVM IR");
    auto llvmModule = mlir::translateModuleToLLVMIR(module, *llvmContext);
    translationTiming.stop();
    if (!llvmModule)
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to emit LLVM IR\n";
        return -1;
    }

    // what an importer of a library would read: a program run here is no library
    takeLibraryDeclarations(*llvmModule, "");

    auto tmBuilderOrError = getJitTargetMachineBuilder();
    if (!tmBuilderOrError)
    {
        auto err = tmBuilderOrError.takeError();
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to create a JITTargetMachineBuilder for the host, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return -1;
    }

    auto tmOrError = tmBuilderOrError->createTargetMachine();
    if (!tmOrError)
    {
        auto err = tmOrError.takeError();
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to create a TargetMachine for the host, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return -1;
    }

    llvmModule->setDataLayout((*tmOrError)->createDataLayout());
    llvmModule->setTargetTriple((*tmOrError)->getTargetTriple());

    // the host's machine, which is what the JIT compiles with: the optimizer's cost model has to
    // be for the CPU the code is generated for
    auto optimizationTiming = compileTiming().nest("LLVM optimization");
    auto optPipeline = getTransformer(enableOpt, optLevel, sizeLevel, compileOptions, tmOrError->get());
    auto optimizationError = optPipeline(llvmModule.get());
    optimizationTiming.stop();
    if (auto err = std::move(optimizationError))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to optimize LLVM IR, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return -1;
    }

    // after the optimizer, so it cannot inline an entry with debug info into a thunk without any
    if (auto err = addEntryThunk(*llvmModule, mainFuncName.getValue()))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << err << "\n";
        llvm::consumeError(std::move(err));
        return -1;
    }

    addJitImageStart(*llvmModule);

    auto jit = createJit(std::move(*tmBuilderOrError), needsGCEnableThreadsStandIn);
    if (!jit)
    {
        return -1;
    }

    if (auto err = jit->addIRModule(llvm::orc::ThreadSafeModule(std::move(llvmModule), std::move(llvmContext))))
    {
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to add the module to the JIT engine, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return -1;
    }

    // The module is compiled when a symbol of it is first asked for, whole. Asked for here, before anything of the
    // program runs: initializing the JIT compiles it and runs its global constructors in one step.
    if (auto entryThunk = jit->lookup(JIT_ENTRY_THUNK_NAME); !entryThunk)
    {
        // (said by runJitProgram, which fails on it as well)
        llvm::consumeError(entryThunk.takeError());
    }

    if (hasBackendError)
    {
        return -1;
    }

    return runJitProgram(keepJit(std::move(jit)), {}, module.lookupSymbol(MLIR_GCTORS) != nullptr);
}

// The JIT with its cache: the program and every .ts module it imports are each an object of
// their own, compiled - or found already compiled - by buildJitUnits (jitcache.cpp), and loaded
// side by side, as the objects of a compiled program are linked.
int runJitCached(int argc, char **argv, CompileOptions &compileOptions)
{
    if (!checkInProcessJit(compileOptions))
    {
        return -1;
    }

    llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);

    llvm::PrettyStackTraceProgram X(argc, argv);
    llvm::setBugReportMsg("PLEASE submit a bug report to https://github.com/ASDAlexander77/TypeScriptCompiler/issues and include the crash backtrace.");

    llvm::llvm_shutdown_obj Y; // Call llvm_shutdown() on exit.

    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    if (auto result = prepareJitProcess(compileOptions, /*nativeImage=*/jitNative))
    {
        return result;
    }

    // before a library is loaded: its global constructors already allocate from the program's heap
    jitChooseHeap(compileOptions);

    auto needsGCEnableThreadsStandIn = false;
    if (auto result = loadJitSharedLibraries(needsGCEnableThreadsStandIn))
    {
        return result;
    }

    auto tmBuilderOrError = getJitTargetMachineBuilder();
    if (!tmBuilderOrError)
    {
        auto err = tmBuilderOrError.takeError();
        llvm::WithColor::error(llvm::errs(), "tslang") << "failed to create a JITTargetMachineBuilder for the host, error: " << err << "\n";
        llvm::consumeError(std::move(err));
        return -1;
    }

    std::vector<JitUnit> units;
    if (auto result = buildJitUnits(argv[0], inputFilename.getValue(), compileOptions, *tmBuilderOrError, units))
    {
        return result;
    }

    std::vector<std::string> initFunctions;
    auto hasGCtorsMethod = false;
    for (auto &unit : units)
    {
        if (!unit.initFunction.empty())
        {
            initFunctions.push_back(unit.initFunction);
        }

        hasGCtorsMethod |= unit.isMain && unit.hasGCtorsMethod;
    }

#ifdef _WIN32
    if (jitNative)
    {
        auto tmOrError = tmBuilderOrError->createTargetMachine();
        if (!tmOrError)
        {
            auto err = tmOrError.takeError();
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to create a TargetMachine for the host, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return -1;
        }

        std::string dllPath;
        if (auto result = linkJitUnits(argv[0], units, compileOptions, **tmOrError, dllPath))
        {
            return result;
        }

        return runNativeProgram(dllPath, initFunctions, hasGCtorsMethod);
    }
#endif

    auto jit = createJit(std::move(*tmBuilderOrError), needsGCEnableThreadsStandIn);
    if (!jit)
    {
        return -1;
    }

    for (auto &unit : units)
    {
        if (auto err = jit->addObjectFile(std::move(unit.object)))
        {
            llvm::WithColor::error(llvm::errs(), "tslang") << "failed to add '" << unit.sourcePath << "' to the JIT engine, error: " << err << "\n";
            llvm::consumeError(std::move(err));
            return -1;
        }
    }

    return runJitProgram(keepJit(std::move(jit)), initFunctions, hasGCtorsMethod);
}
