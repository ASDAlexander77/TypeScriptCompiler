// gpuLaunch: the kernels a program launches, compiled for the GPUs and embedded in the program (docs/gpu.md).
//
// MLIRGen (mlirGenGpuLaunch) turns `gpuLaunch(kernel, n, ...args)` into a call of a declared stub
// `__tslang_gpu_launch|<kernel>|<kinds>(kernel, n, args...)`; `@kernel` marks the kernel with the attribute
// "tslang.gpu_kernel". Here, on the program's LLVM module before it is optimized:
//   1. a copy of the module becomes the device module (prepareDeviceModule): the kernels and what they reach,
//      the rest dropped, and what cannot run on a GPU refused. Then, per GPU of --gpu-arch, a copy of that is
//      given an entry `__gpu_<kernel>(i32 n, args...)` per kernel, which runs `kernel(i, args...)` for the
//      thread's i < n, and compiled (compileForTarget)
//   2. the program gets a table of those images, { kind, arch, code, size } each, and each stub call becomes a
//      call of the runtime's __tslang_gpu_run(images, count, entry, n, argc, kinds, args)
//      (lib/TypeScriptAsyncRuntime/GpuRuntime.c), which uses the first image a driver on the machine loads
// `gpuReduce(kernel, n, ...args)` is the stub `__tslang_gpu_reduce|<kernel>|<kinds>`, returning the sum: the kernel
// gets a second entry, `__gpu_reduce_<kernel>(i32 threads, sums, i32 n, args...)`, each of at most reduceThreads
// threads adding up its share of the indices, each block's threads their sums into one of reduceSums sums (in
// shared memory, always in the same pairs: no atomics, so a sum is the same on every run), which the call adds up.
// The kernel stays an ordinary function of the program as well, so `kernel(i, ...)` still runs on the CPU.
// The same happens for --emit=jit (getTransformer runs here first for every path); there the runtime is
// tslang's own copy (jit.cpp), and the JIT cache keys its objects on the GPUs.
//
// The GPUs (--gpu-arch, or TSLANG_GPU_ARCH; by default every one this tslang's LLVM can compile for):
//   NVIDIA (sm_*):  nvptx64 -> PTX text, which the CUDA driver compiles for the GPU it runs on (PTX is forward
//                   compatible, so sm_75 runs on Turing and newer). Default sm_75
//   AMD (gfx*):     amdgcn -> an object linked by ld.lld into a code object for that GPU, or for a family of them
//                   (gfx11-generic). ld.lld is TSLANG_LLD, or found next to tslang, in the HIP SDK (HIP_PATH) or
//                   on PATH; failing that, the wasm-ld next to tslang (the same lld, run with `-flavor gnu`),
//                   which tslang's release package has. Default: the RDNA 2, 3 and 4 families
//   Intel (intel, spirv*): spirv64 (SPIR-V 1.2, OpenCL's flavour), which the Level Zero driver compiles for the
//                   GPU it runs on. Every pointer in the kernels becomes a generic one (toGenericPointers). There
//                   is no trap: a write past an array's end is undefined there
// A GPU named in --gpu-arch that cannot be compiled for is an error; a default one is left out with a warning
// (AMD's, with no ld.lld to be found, say).
// TSLANG_GPU_DUMP=<path> writes each GPU's code (the PTX, the code object, the SPIR-V) to <path>.<arch>.
//
// The device code is what the kernel's own LLVM IR is: an array is its { data, length, capacity } header, which
// the runtime copies to the GPU. A write past an array's end, which would grow it, traps on the GPU instead (in a
// kernel that waits at gpuBarrier it does nothing, guardBarrierKernels).
// A kernel that calls anything not in the program (the GC, the C library) is refused here, by name.

#include "TypeScript/Defines.h"
#include "TypeScript/Pass/NumberToIntPass.h"

#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/InstSimplifyPass.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LoopUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LowerAtomic.h"

#include <functional>
#include <map>
#include <mutex>
#include <set>

// gpumathIr: the GPU's Math library as LLVM IR text, NUL-terminated (gpumath/, embedded by gpumath/embed.cmake)
#include "gpumath_ir.inc"
// gpumatmulIr: gpuMatMul's kernels as LLVM IR text, NUL-terminated (gpumatmul/, made by gpumatmul/generate.py)
#include "gpumatmul_ir.inc"

#define STUB_PREFIX "__tslang_gpu_launch|"
#define REDUCE_STUB_PREFIX "__tslang_gpu_reduce|"
#define KERNEL_ATTR "tslang.gpu_kernel"

namespace
{

// a kernel's block (`@kernel({ block: [16, 16] })`, the function attribute "tslang.gpu_block" = "16,16"): its
// threads in x, y and z, and how many of those it gave; blocks of 256 when it gave none (kernelBlock)
struct BlockShape
{
    unsigned size[3] = {256, 1, 1};
    unsigned dimensions = 1;
    bool given = false;

    unsigned threads() const
    {
        return size[0] * size[1] * size[2];
    }

    bool operator==(const BlockShape &other) const
    {
        return size[0] == other.size[0] && size[1] == other.size[1] && size[2] == other.size[2];
    }
};

struct LaunchStub
{
    llvm::Function *stub;
    std::string kernelName;
    llvm::SmallVector<int32_t> kinds;
    // gpuReduce's: the sum of what the kernel returns; gpuMin's and gpuMax's the least or the greatest (reduceOp)
    bool reduce = false;
    int reduceOp = 0;
    // gpuLaunch(kernel, [w, h], ...) and [w, h, d]: 2 and 3, the kernel taking x, y (and z) first
    unsigned dimensions = 1;
    // the kernel's block
    BlockShape block;
};

// gpuReduce: at most this many threads, each adding up every reduceThreads-th index into a sum of its own; a block
// of gpuBlockThreads adds those up into one of reduceSums sums (one per block: reduceThreads / gpuBlockThreads of
// them) the CPU then adds up. Enough threads to fill a large GPU, few enough sums that bringing them back is cheap.
constexpr int32_t reduceThreads = 65536;
constexpr int32_t reduceSums = 256;
// GpuRuntime.c's GPU_ARRAY_PER_LAUNCH: the sums, on the caller's stack, are not kept on the GPU by gpuBatch
constexpr int32_t arrayPerLaunch = 0x20000;

// the threads of a block: GpuRuntime.c's __tslang_gpu_run launches blocks of this many, on every GPU, unless the
// kernel has a block of its own (`@kernel({ block: ... })`, BlockShape); gpuReduce's always
constexpr int32_t gpuBlockThreads = 256;
// a reduce's blocks each have a sum of their own
static_assert(reduceThreads / gpuBlockThreads <= reduceSums);

// What a kernel's threads share within their block (MLIRGenImpl::mlirGenGpuBlockBuiltin): declared stubs, which a
// kernel gets as the GPU's own (lowerBlockBuiltins) and the program's CPU code as a stop (stopBlockBuiltinsOnCpu)
#define THREAD_INDEX_STUB "__tslang_gpu_thread_index"
#define BLOCK_INDEX_STUB "__tslang_gpu_block_index"
#define BLOCK_SIZE_STUB "__tslang_gpu_block_size"
#define BARRIER_STUB "__tslang_gpu_barrier"
#define SHARED_STUB_PREFIX "__tslang_gpu_shared|"
// gpuMatMul's kernels' call (MLIRGenImpl::mlirGenGpuMatMul): `__tslang_gpu_matmul|<f32|f64>|<nn|nt|tn>|<0|1>(c, a, b,
// m, n, k)`, the arrays' headers, which linkMatMulLibrary makes a call of the generated kernel (gpumatmul.ll) of
// that element type, form and accumulate; on the CPU a stop, as the block's builtins (it runs a whole block)
#define MATMUL_STUB_PREFIX "__tslang_gpu_matmul|"
// the device module's own (guardBarrierKernels): whether a pointer is into the block's shared memory; and a
// barrier kernel's mark, whose last parameter is whether the thread runs for an index below n
#define IS_SHARED_STUB "__tslang_gpu_is_shared"
// the lanes of an Intel kernel's subgroup (a warp), pinned so that every kernel has the same
#define INTEL_SUBGROUP_SIZE 16
#define ACTIVE_ATTR "tslang.gpu_active"
// a kernel's first write or read past an array's end (recordKernelFaults), which GpuRuntime.c reads after it ran:
// { i32 flag, i32 thread, i64 index, i64 length }; the thread (its x) is the GPU's to say
#define FAULT_GLOBAL "__tslang_gpu_fault"
#define FAULT_RECORD_FUNCTION "__tslang_gpu_fault_record"
// the record's flag: what the fault was (GpuRuntime.c's GPU_FAULT_WRITE and GPU_FAULT_READ)
#define FAULT_WRITE 1
#define FAULT_READ 2
// a call of a function that calls itself deeper than RECURSION_DEPTH (unrollKernelRecursion): GpuRuntime.c's
// GPU_FAULT_DEEP, the record's index the depth; made as a call of RECURSION_STUB, which recordKernelFaults records
#define FAULT_DEEP 3
#define RECURSION_STUB "__tslang_gpu_too_deep"
#define RECURSION_DEPTH 16
// the instructions a kernel's inlined copies may come to (an error past it)
#define RECURSION_BUDGET 200000
// a call of a function that calls itself, made a loop over a stack of its own (stackKernelRecursion), with the stack
// full: GpuRuntime.c's GPU_FAULT_STACK, the record's index the stack's depth in calls; made as a call of STACK_STUB
// (given that depth), which recordKernelFaults records
#define FAULT_STACK 4
#define STACK_STUB "__tslang_gpu_stack_full"
// the bytes of such a stack, per GPU thread: its depth in calls is as many of the function's frames as fit
// (STACK_DEPTH_MIN to STACK_DEPTH_MAX: a frame of more than 1 KB still has 16, past the 16 KB). A GPU keeps a
// thread's local memory for every thread it can run at once, so the stack's bytes times those (on an RTX 5080,
// about 130000) are its memory
#define STACK_BYTES 16384
#define STACK_DEPTH_MIN 16
#define STACK_DEPTH_MAX 100000
// the zeroes a read past an array's end reads instead (recordKernelFaults): an element of at most this many bytes
#define ZERO_SLOT_BYTES 64
// what a read past the end of an array of class objects gives instead of an object (skippedRead): an object's
// bytes are at most 0xffff (GpuRuntime.c's GPU_OBJECT(S) kinds)
#define DUMMY_OBJECT "__tslang_gpu_dummy_object"
// print in a kernel (recordPrints): MLIRGenImpl::mlirGenGpuPrint's functions, each a print site; the GPU's records
// of their calls, { i32 cursor, i32 dropped, [PRINT_WORDS x i64] }, which GpuRuntime.c reads after the kernel and
// replays through PRINT_REPLAY (made in the host module); __tslang_gpu_print_to(replay) before a launch whose kernel
// prints
#define PRINT_ATTR "tslang.gpu_print"
#define PRINT_GLOBAL "__tslang_gpu_print"
#define PRINT_WORDS (1 << 18)
#define PRINT_REPLAY "__tslang_gpu_print_replay"
#define DUMMY_OBJECT_BYTES 0x10000
// a method a subclass overrides, called in a kernel (devirtualizeCalls): the CPU's addresses of the vtables its
// calls choose by, [N x i64] in the device module, which GpuRuntime.c writes from VTABLES_HOST, the host's [N x ptr]
// (given by __tslang_gpu_vtables_to before a launch)
#define VTABLES_GLOBAL "__tslang_gpu_vtables"
#define VTABLES_HOST ".gpu.vtables"
#define FAULT_THREAD_STUB "__tslang_gpu_fault_thread"
// What a warp's threads share (MLIRGenImpl::mlirGenGpuWarpBuiltin; docs/gpu.md): its lanes run together, and a
// kernel that uses these runs like a barrier kernel, on every thread of its blocks (reachesBarrier), so that no
// lane of a warp is left out by the `i < n` check. gpuShuffle's stubs are
// `__tslang_gpu_warp_shuffle.<idx|down|xor>.<type>`, the value's type only to keep each stub's own signature.
#define WARP_STUB_PREFIX "__tslang_gpu_warp_"
#define WARP_LANE_STUB "__tslang_gpu_warp_lane"
#define WARP_SIZE_STUB "__tslang_gpu_warp_size"
#define WARP_BALLOT_STUB "__tslang_gpu_warp_ballot"
#define WARP_ALL_STUB "__tslang_gpu_warp_all"
#define WARP_ANY_STUB "__tslang_gpu_warp_any"
#define WARP_SHUFFLE_PREFIX "__tslang_gpu_warp_shuffle."

// a warp builtin's name in the program, for messages
std::string warpBuiltinWhat(llvm::StringRef name)
{
    if (name == WARP_LANE_STUB)
        return "gpuLaneIndex()";
    if (name == WARP_SIZE_STUB)
        return "gpuWarpSize()";
    if (name == WARP_BALLOT_STUB)
        return "gpuBallot()";
    if (name == WARP_ALL_STUB)
        return "gpuAll()";
    if (name == WARP_ANY_STUB)
        return "gpuAny()";
    if (name.starts_with(WARP_SHUFFLE_PREFIX "down"))
        return "gpuShuffleDown()";
    if (name.starts_with(WARP_SHUFFLE_PREFIX "up"))
        return "gpuShuffleUp()";
    if (name.starts_with(WARP_SHUFFLE_PREFIX "xor"))
        return "gpuShuffleXor()";
    if (name.starts_with(WARP_SHUFFLE_PREFIX))
        return "gpuShuffle()";
    return "";
}

// gpuThreadIndex(d), gpuBlockIndex(d), gpuBlockSize(d): the stub of x is THREAD_INDEX_STUB (and the others), of y
// `<stub>|1`, of z `<stub>|2`. The stub without the dimension, and the dimension.
std::pair<llvm::StringRef, unsigned> blockBuiltinOf(llvm::StringRef name)
{
    if (name.starts_with(SHARED_STUB_PREFIX))
    {
        return {name, 0};
    }

    auto [stub, dimension] = name.split('|');
    unsigned value = 0;
    if (!dimension.empty() && (dimension.getAsInteger(10, value) || value > 2))
    {
        return {name, 0};
    }

    return {stub, value};
}

bool isBlockBuiltin(llvm::StringRef name)
{
    auto stub = blockBuiltinOf(name).first;
    return stub == THREAD_INDEX_STUB || stub == BLOCK_INDEX_STUB || stub == BLOCK_SIZE_STUB || name == BARRIER_STUB ||
           name.starts_with(SHARED_STUB_PREFIX) || name == IS_SHARED_STUB || name.starts_with(WARP_STUB_PREFIX) ||
           name == FAULT_THREAD_STUB || name.starts_with(MATMUL_STUB_PREFIX);
}

BlockShape kernelBlock(const llvm::Function *kernel)
{
    BlockShape shape;
    auto attribute = kernel ? kernel->getFnAttribute("tslang.gpu_block") : llvm::Attribute();
    if (!attribute.isStringAttribute())
    {
        return shape;
    }

    llvm::SmallVector<llvm::StringRef> parts;
    attribute.getValueAsString().split(parts, ',');
    shape.given = true;
    shape.dimensions = (unsigned)std::min<size_t>(parts.size(), 3);
    shape.size[0] = shape.size[1] = shape.size[2] = 1;
    for (unsigned dimension = 0; dimension < shape.dimensions; dimension++)
    {
        parts[dimension].getAsInteger(10, shape.size[dimension]);
    }

    return shape;
}

// whether a function waits at gpuBarrier or uses a warp's builtins, itself or through what it calls: either needs
// every thread of its block (a barrier kernel)
// Math.random() in a kernel (the program's call of the default library's, `Math.random`): each thread has
// random numbers of its own. The kernel's entry takes the launch's seed last (an i64, which the runtime gives each
// launch afresh: GpuRuntime.c's GPU_ARG_SEED), and each call of the kernel starts its state from that seed mixed
// with the kernel's index (i, or x, y, z); each call steps it (SplitMix64) and gives its top 53 bits as a number in
// [0, 1). The functions on the way from the kernel to the call are inlined into the entry for it (lowerHidden).
#define RANDOM_FUNCTION "Math.random"
#define GPU_ARG_SEED (-3)

// a global of the program, not one of the GPU's own (the fault record, the dummy object, prints, the vtables)
bool isKernelVariableName(llvm::StringRef name)
{
    return name != FAULT_GLOBAL && name != DUMMY_OBJECT && name != PRINT_GLOBAL && name != VTABLES_GLOBAL;
}

// A variable of the program a kernel reads (a number, an integer, a float or a boolean, read whole, never
// written): its value at the launch is the entry's to take, after the kernel's arguments (before the seed), as a
// scalar argument is, and its reads become that argument (lowerHidden), since the GPU does not share the
// program's memory.
bool isKernelVariable(llvm::GlobalVariable &global)
{
    if (global.isConstant() || global.isDeclaration() || global.use_empty() || !isKernelVariableName(global.getName()))
    {
        return false;
    }

    auto type = global.getValueType();
    if (!(type->isIntegerTy() && type->getIntegerBitWidth() <= 64) && !type->isFloatTy() && !type->isDoubleTy())
    {
        return false;
    }

    for (auto user : global.users())
    {
        auto load = llvm::dyn_cast<llvm::LoadInst>(user);
        if (!load || load->getType() != type || load->isVolatile() || load->isAtomic())
        {
            return false;
        }
    }

    return true;
}

std::set<llvm::Function *> reachedFrom(llvm::ArrayRef<llvm::Function *> roots);

// the program's variables a kernel reads, itself or through what it calls, by name (the same on every clone of
// the module: the host's kinds and each GPU's entry agree)
std::vector<std::string> kernelVariables(llvm::Function *kernel)
{
    std::set<std::string> names;
    if (kernel)
    {
        for (auto function : reachedFrom({kernel}))
        {
            for (auto &instruction : llvm::instructions(*function))
            {
                if (auto load = llvm::dyn_cast<llvm::LoadInst>(&instruction))
                {
                    if (auto global = llvm::dyn_cast<llvm::GlobalVariable>(load->getPointerOperand()))
                    {
                        if (isKernelVariable(*global))
                        {
                            names.insert(global->getName().str());
                        }
                    }
                }
            }
        }
    }

    return std::vector<std::string>(names.begin(), names.end());
}

// how a variable's value goes to the entry: its parameter type, and its kind for the runtime (0 an i32 or a
// float's bits, -1 an f64, -2 an i64)
llvm::Type *kernelVariableParamType(llvm::Type *type)
{
    if (type->isDoubleTy() || type->isFloatTy())
    {
        return type;
    }

    return type->getIntegerBitWidth() > 32 ? type : llvm::Type::getInt32Ty(type->getContext());
}

int32_t kernelVariableKind(llvm::Type *type)
{
    if (type->isDoubleTy())
    {
        return -1;
    }

    return type->isIntegerTy() && type->getIntegerBitWidth() > 32 ? -2 : 0;
}

bool reachesRandom(llvm::Function *function)
{
    llvm::SmallVector<llvm::Function *> work{function};
    llvm::SmallPtrSet<llvm::Function *, 16> seen;
    while (!work.empty())
    {
        auto current = work.pop_back_val();
        if (!current || !seen.insert(current).second)
        {
            continue;
        }

        if (current->getName() == RANDOM_FUNCTION)
        {
            return true;
        }

        for (auto &instruction : llvm::instructions(*current))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
            {
                if (auto callee = llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts()))
                {
                    work.push_back(callee);
                }
            }
        }
    }

    return false;
}

bool reachesBarrier(llvm::Function *function)
{
    llvm::SmallVector<llvm::Function *> work{function};
    llvm::SmallPtrSet<llvm::Function *, 16> seen;
    while (!work.empty())
    {
        auto current = work.pop_back_val();
        if (!seen.insert(current).second)
        {
            continue;
        }

        if (current->getName() == BARRIER_STUB || current->getName().starts_with(WARP_STUB_PREFIX))
        {
            return true;
        }

        for (auto &instruction : llvm::instructions(*current))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
            {
                if (auto callee = llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts()))
                {
                    work.push_back(callee);
                }
            }
        }
    }

    return false;
}

// a GPU the kernels are compiled for
struct GpuTarget
{
    // the runtime's kinds (GpuRuntime.c)
    enum Kind
    {
        Nvidia = 1,
        Amd = 2,
        Intel = 3
    } kind;
    std::string arch;

    bool amd() const
    {
        return kind == Amd;
    }

    bool intel() const
    {
        return kind == Intel;
    }

    static std::optional<GpuTarget> parse(llvm::StringRef arch)
    {
        if (arch.starts_with("sm_"))
        {
            return GpuTarget{Nvidia, arch.str()};
        }

        if (arch.starts_with("gfx"))
        {
            return GpuTarget{Amd, arch.str()};
        }

        if (arch == "intel" || arch.starts_with("spirv"))
        {
            return GpuTarget{Intel, arch.str()};
        }

        return std::nullopt;
    }

    // whether this tslang has the LLVM backend
    bool linked() const
    {
        switch (kind)
        {
        case Nvidia:
#ifdef TSLANG_TARGET_NVPTX
            return true;
#else
            return false;
#endif
        case Amd:
#ifdef TSLANG_TARGET_AMDGPU
            return true;
#else
            return false;
#endif
        default:
#ifdef TSLANG_TARGET_SPIRV
            return true;
#else
            return false;
#endif
        }
    }

    const char *backend() const
    {
        switch (kind)
        {
        case Amd:
            return "AMDGPU (AMD GPUs)";
        case Intel:
            return "SPIRV (Intel GPUs)";
        default:
            return "NVPTX (NVIDIA GPUs)";
        }
    }

    const char *triple() const
    {
        switch (kind)
        {
        case Amd:
            return "amdgcn-amd-amdhsa";
        case Intel:
            // SPIR-V 1.2, what OpenCL 2.2 drivers (Intel's Level Zero among them) all read; the backend's own
            // default is a newer version
            return "spirv64v1.2-unknown-unknown";
        default:
            return "nvptx64-nvidia-cuda";
        }
    }
};

// what --gpu-arch is when it is not given: every GPU this tslang can compile for. NVIDIA's PTX and Intel's
// SPIR-V are compiled by their drivers for the GPU present; AMD's code is a GPU's own, so a family each:
// RDNA 2, RDNA 3 and RDNA 4
std::vector<GpuTarget> defaultTargets()
{
    std::vector<GpuTarget> targets;
    for (auto arch : {"sm_75", "gfx10-3-generic", "gfx11-generic", "gfx12-generic", "intel"})
    {
        auto target = GpuTarget::parse(arch);
        if (target->linked())
        {
            targets.push_back(*target);
        }
    }

    return targets;
}

std::string entryName(llvm::StringRef kernelName)
{
    // PTX names: letters, digits, _ and $ (a `.` in a tslang name is not one)
    std::string name = "__gpu_";
    for (auto c : kernelName)
    {
        name += (llvm::isAlnum(c) || c == '_' || c == '$') ? c : '_';
    }

    return name;
}

// a kernel launched on a grid has an entry of its own: __gpu_<kernel>_2d, _3d
std::string launchEntryName(llvm::StringRef kernelName, unsigned dimensions)
{
    return dimensions == 1 ? entryName(kernelName) : entryName(kernelName) + "_" + std::to_string(dimensions) + "d";
}

// gpuReduce's sum, gpuMin's least, gpuMax's greatest
enum ReduceOp
{
    reduceSum = 0,
    reduceMin = 1,
    reduceMax = 2
};

std::string reduceEntryName(llvm::StringRef kernelName, int op = reduceSum)
{
    return (op == reduceMin ? "__gpu_reduce_min_" : op == reduceMax ? "__gpu_reduce_max_" : "__gpu_reduce_") +
           entryName(kernelName).substr(sizeof("__gpu_") - 1);
}

// a reduction's value of no indices: 0, or for the least Infinity (an integer's greatest), for the greatest
// -Infinity (its least), as Math.min() and Math.max() are
llvm::Constant *reduceIdentity(llvm::Type *type, int op)
{
    if (op == reduceSum)
    {
        return llvm::Constant::getNullValue(type);
    }

    if (type->isFloatingPointTy())
    {
        return llvm::ConstantFP::getInfinity(type, op == reduceMax);
    }

    auto bits = type->getIntegerBitWidth();
    return llvm::ConstantInt::get(type, op == reduceMin ? llvm::APInt::getSignedMaxValue(bits)
                                                        : llvm::APInt::getSignedMinValue(bits));
}

// two values of a reduction as one: their sum, or the least or the greatest as Math.min and Math.max take it (a NaN
// is the result, and -0 is less than 0)
llvm::Value *reduceCombine(llvm::IRBuilder<> &builder, int op, llvm::Value *a, llvm::Value *b)
{
    auto type = a->getType();
    if (op == reduceSum)
    {
        return type->isFloatingPointTy() ? builder.CreateFAdd(a, b) : builder.CreateAdd(a, b);
    }

    if (!type->isFloatingPointTy())
    {
        auto aFirst = op == reduceMin ? builder.CreateICmpSLT(a, b) : builder.CreateICmpSGT(a, b);
        return builder.CreateSelect(aFirst, a, b);
    }

    auto bitsType = builder.getIntNTy(type->getPrimitiveSizeInBits());
    auto aBits = builder.CreateBitCast(a, bitsType);
    auto bBits = builder.CreateBitCast(b, bitsType);
    // equal: 0 and -0 differ only in the sign, which the least has and the greatest has not
    auto equal = builder.CreateBitCast(op == reduceMin ? builder.CreateOr(aBits, bBits) : builder.CreateAnd(aBits, bBits),
                                       type);
    auto aFirst = op == reduceMin ? builder.CreateFCmpOLT(a, b) : builder.CreateFCmpOGT(a, b);
    auto picked = builder.CreateSelect(aFirst, a, builder.CreateSelect(builder.CreateFCmpOEQ(a, b), equal, b));
    return builder.CreateSelect(builder.CreateFCmpUNO(a, a), a, builder.CreateSelect(builder.CreateFCmpUNO(b, b), b, picked));
}

llvm::Error makeError(const llvm::Twine &message)
{
    return llvm::createStringError(llvm::inconvertibleErrorCode(), "gpuLaunch: " + message);
}

// an OpenCL work-item function, which the SPIR-V backend makes its builtin
llvm::Value *openClCall(llvm::IRBuilder<> &builder, llvm::StringRef name, llvm::Type *result,
                        llvm::ArrayRef<llvm::Value *> args)
{
    auto &module = *builder.GetInsertBlock()->getModule();
    llvm::SmallVector<llvm::Type *> types;
    for (auto arg : args)
    {
        types.push_back(arg->getType());
    }

    auto callee = module.getOrInsertFunction(name, llvm::FunctionType::get(result, types, false));
    llvm::cast<llvm::Function>(callee.getCallee())->setCallingConv(llvm::CallingConv::SPIR_FUNC);
    auto call = builder.CreateCall(callee, args);
    call->setCallingConv(llvm::CallingConv::SPIR_FUNC);
    return call;
}

// the thread's place in its block, the block's among the blocks, and the block's size, in a dimension (0 x, 1 y,
// 2 z), each an i32, as the GPU has them
enum class BlockValue
{
    Thread,
    Block,
    Size
};

llvm::Value *blockValue(llvm::IRBuilder<> &builder, const GpuTarget &target, BlockValue what, unsigned dimension)
{
    auto i32 = builder.getInt32Ty();
    if (target.intel())
    {
        auto name = what == BlockValue::Thread  ? "_Z12get_local_idj"
                    : what == BlockValue::Block ? "_Z12get_group_idj"
                                                : "_Z14get_local_sizej";
        return builder.CreateTrunc(openClCall(builder, name, builder.getInt64Ty(), {builder.getInt32(dimension)}), i32);
    }

    if (target.amd())
    {
        if (what == BlockValue::Size)
        {
            // the dispatch packet's workgroup_size_x, _y, _z (u16s at bytes 4, 6, 8 of hsa_kernel_dispatch_packet_t)
            auto packet = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_dispatch_ptr, {});
            auto sizeAddress = builder.CreateConstInBoundsGEP1_64(builder.getInt8Ty(), packet, 4 + 2 * dimension);
            return builder.CreateZExt(builder.CreateAlignedLoad(builder.getInt16Ty(), sizeAddress, llvm::Align(2)), i32);
        }

        static const llvm::Intrinsic::ID threads[] = {llvm::Intrinsic::amdgcn_workitem_id_x,
                                                      llvm::Intrinsic::amdgcn_workitem_id_y,
                                                      llvm::Intrinsic::amdgcn_workitem_id_z};
        static const llvm::Intrinsic::ID blocks[] = {llvm::Intrinsic::amdgcn_workgroup_id_x,
                                                     llvm::Intrinsic::amdgcn_workgroup_id_y,
                                                     llvm::Intrinsic::amdgcn_workgroup_id_z};
        return builder.CreateIntrinsic(what == BlockValue::Thread ? threads[dimension] : blocks[dimension], {});
    }

    static const llvm::Intrinsic::ID threads[] = {llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x,
                                                  llvm::Intrinsic::nvvm_read_ptx_sreg_tid_y,
                                                  llvm::Intrinsic::nvvm_read_ptx_sreg_tid_z};
    static const llvm::Intrinsic::ID blocks[] = {llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_x,
                                                 llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_y,
                                                 llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_z};
    static const llvm::Intrinsic::ID sizes[] = {llvm::Intrinsic::nvvm_read_ptx_sreg_ntid_x,
                                                llvm::Intrinsic::nvvm_read_ptx_sreg_ntid_y,
                                                llvm::Intrinsic::nvvm_read_ptx_sreg_ntid_z};
    return builder.CreateIntrinsic(what == BlockValue::Thread  ? threads[dimension]
                                   : what == BlockValue::Block ? blocks[dimension]
                                                               : sizes[dimension],
                                   {});
}

// the thread's index, i = block index * block size + thread index in the block
llvm::Value *threadIndex(llvm::IRBuilder<> &builder, const GpuTarget &target)
{
    if (target.intel())
    {
        // OpenCL's get_global_id(0), which the SPIR-V backend makes the GlobalInvocationId builtin
        auto &module = *builder.GetInsertBlock()->getModule();
        auto i64 = builder.getInt64Ty();
        auto getGlobalId = module.getOrInsertFunction("_Z13get_global_idj",
                                                      llvm::FunctionType::get(i64, {builder.getInt32Ty()}, false));
        auto callee = llvm::cast<llvm::Function>(getGlobalId.getCallee());
        callee->setCallingConv(llvm::CallingConv::SPIR_FUNC);
        auto call = builder.CreateCall(getGlobalId, {builder.getInt32(0)});
        call->setCallingConv(llvm::CallingConv::SPIR_FUNC);
        return builder.CreateTrunc(call, builder.getInt32Ty(), "i");
    }

    if (!target.amd())
    {
        auto tid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x, {});
        auto ctaid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_x, {});
        auto ntid = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_ntid_x, {});
        return builder.CreateAdd(builder.CreateMul(ctaid, ntid), tid, "i");
    }

    // the block size is the dispatch packet's workgroup_size_x (a u16 at byte 4 of hsa_kernel_dispatch_packet_t)
    auto workitem = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_workitem_id_x, {});
    auto workgroup = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_workgroup_id_x, {});
    auto packet = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_dispatch_ptr, {});
    auto sizeAddress = builder.CreateConstInBoundsGEP1_64(builder.getInt8Ty(), packet, 4);
    auto size = builder.CreateZExt(builder.CreateAlignedLoad(builder.getInt16Ty(), sizeAddress, llvm::Align(4)),
                                   builder.getInt32Ty());
    return builder.CreateAdd(builder.CreateMul(workgroup, size), workitem, "i");
}

// AMD keeps its stack in address space 5 and its globals in 1, where the host's IR has them in 0 (generic): each
// moves there, and its uses read it through a cast to generic
void moveToAmdAddressSpaces(llvm::Module &device)
{
    const unsigned globalSpace = 1;
    const unsigned privateSpace = 5;

    for (auto &global : llvm::make_early_inc_range(device.globals()))
    {
        if (global.getAddressSpace() != 0)
        {
            continue;
        }

        auto moved = new llvm::GlobalVariable(device, global.getValueType(), global.isConstant(), global.getLinkage(),
                                              global.hasInitializer() ? global.getInitializer() : nullptr, "",
                                              nullptr, llvm::GlobalValue::NotThreadLocal, globalSpace);
        moved->takeName(&global);
        moved->setAlignment(global.getAlign());
        global.replaceAllUsesWith(llvm::ConstantExpr::getAddrSpaceCast(moved, global.getType()));
        global.eraseFromParent();
    }

    llvm::SmallVector<llvm::AllocaInst *> allocas;
    for (auto &function : device)
    {
        for (auto &inst : llvm::instructions(function))
        {
            if (auto alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst); alloca && alloca->getAddressSpace() != privateSpace)
            {
                allocas.push_back(alloca);
            }
        }
    }

    for (auto alloca : allocas)
    {
        llvm::IRBuilder<> builder(alloca);
        auto moved = builder.CreateAlloca(alloca->getAllocatedType(), privateSpace, alloca->getArraySize());
        moved->setAlignment(alloca->getAlign());
        moved->takeName(alloca);
        alloca->replaceAllUsesWith(builder.CreateAddrSpaceCast(moved, alloca->getType()));
        alloca->eraseFromParent();
    }
}

// SPIR-V's address spaces (OpenCL's): 0 is a thread's own memory (Function), 1 the GPU's (CrossWorkgroup), 4
// generic. The host's IR has every pointer in 0, which on SPIR-V would make every array a thread's private one:
// each pointer type becomes a generic one (4), through every type that holds one ({ ptr, i64, i64 } and the
// like). A local stays in 0 and is seen through a cast to generic; a constant moves to 1 (not 2,
// UniformConstant, which cannot be cast to generic).
class GenericPointerTypes : public llvm::ValueMapTypeRemapper
{
  public:
    static constexpr unsigned genericSpace = 4;
    static constexpr unsigned globalSpace = 1;

    explicit GenericPointerTypes(llvm::LLVMContext &context) : context(context)
    {
    }

    llvm::Type *remapType(llvm::Type *type) override
    {
        if (auto found = remapped.find(type); found != remapped.end())
        {
            return found->second;
        }

        llvm::Type *result = type;
        if (auto pointerType = llvm::dyn_cast<llvm::PointerType>(type))
        {
            if (pointerType->getAddressSpace() == 0)
            {
                result = llvm::PointerType::get(context, genericSpace);
            }
        }
        else if (auto structType = llvm::dyn_cast<llvm::StructType>(type))
        {
            if (structType->isLiteral())
            {
                result = llvm::StructType::get(context, remapAll(structType->elements()), structType->isPacked());
            }
            else if (!structType->isOpaque())
            {
                // named first: it may hold a pointer to itself
                auto generic = llvm::StructType::create(context, (structType->getName() + ".generic").str());
                remapped[type] = generic;
                generic->setBody(remapAll(structType->elements()), structType->isPacked());
                result = generic;
            }
        }
        else if (auto arrayType = llvm::dyn_cast<llvm::ArrayType>(type))
        {
            result = llvm::ArrayType::get(remapType(arrayType->getElementType()), arrayType->getNumElements());
        }
        else if (auto vectorType = llvm::dyn_cast<llvm::VectorType>(type))
        {
            result = llvm::VectorType::get(remapType(vectorType->getElementType()), vectorType->getElementCount());
        }
        else if (auto functionType = llvm::dyn_cast<llvm::FunctionType>(type))
        {
            result = llvm::FunctionType::get(remapType(functionType->getReturnType()),
                                             remapAll(functionType->params()), functionType->isVarArg());
        }

        remapped[type] = result;
        return result;
    }

  private:
    llvm::SmallVector<llvm::Type *> remapAll(llvm::ArrayRef<llvm::Type *> types)
    {
        llvm::SmallVector<llvm::Type *> result;
        for (auto type : types)
        {
            result.push_back(remapType(type));
        }

        return result;
    }

    llvm::LLVMContext &context;
    llvm::DenseMap<llvm::Type *, llvm::Type *> remapped;
};

// A kernel's atomics (Atomics.add(a, i, v) and the rest) are relaxed and the GPU's own, as CUDA's atomicAdd is: what
// one thread's atomic does to an element is seen whole by the others, in no particular order with its other memory
// operations, and the CPU is not looking while the kernel runs. JavaScript's are sequentially consistent, which on a
// GPU is a fence across the whole system around each one, several times slower; on the CPU they stay that.
void relaxAtomics(llvm::Module &device, llvm::StringRef scope)
{
    auto scopeId = device.getContext().getOrInsertSyncScopeID(scope);
    auto relax = [](llvm::AtomicOrdering ordering) {
        return ordering == llvm::AtomicOrdering::NotAtomic || ordering == llvm::AtomicOrdering::Unordered
                   ? ordering
                   : llvm::AtomicOrdering::Monotonic;
    };
    for (auto &function : device)
    {
        for (auto &instruction : llvm::instructions(function))
        {
            if (auto rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&instruction))
            {
                rmw->setOrdering(relax(rmw->getOrdering()));
                rmw->setSyncScopeID(scopeId);
            }
            else if (auto exchange = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&instruction))
            {
                exchange->setSuccessOrdering(relax(exchange->getSuccessOrdering()));
                exchange->setFailureOrdering(relax(exchange->getFailureOrdering()));
                exchange->setSyncScopeID(scopeId);
            }
            else if (auto load = llvm::dyn_cast<llvm::LoadInst>(&instruction); load && load->isAtomic())
            {
                load->setOrdering(relax(load->getOrdering()));
                load->setSyncScopeID(scopeId);
            }
            else if (auto store = llvm::dyn_cast<llvm::StoreInst>(&instruction); store && store->isAtomic())
            {
                store->setOrdering(relax(store->getOrdering()));
                store->setSyncScopeID(scopeId);
            }
        }
    }
}

// SPIR-V's float atomics need an extension (SPV_EXT_shader_atomic_float_add, ..._min_max) not every GPU has, and LLVM's
// backend stops the compiler on one it is not given. Each float atomicrmw becomes the loop any GPU runs: read the
// element, work out the new value, and write it with an integer cmpxchg if the element is still what was read.
void expandFloatAtomics(llvm::Module &device)
{
    llvm::SmallVector<llvm::AtomicRMWInst *> floatAtomics;
    for (auto &function : device)
    {
        for (auto &instruction : llvm::instructions(function))
        {
            if (auto rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&instruction); rmw && rmw->isFloatingPointOperation())
            {
                floatAtomics.push_back(rmw);
            }
        }
    }

    for (auto rmw : floatAtomics)
    {
        auto type = rmw->getType();
        auto bitsType = llvm::IntegerType::get(device.getContext(), type->getPrimitiveSizeInBits());
        auto pointer = rmw->getPointerOperand();
        auto ordering = rmw->getOrdering();

        auto before = rmw->getParent();
        auto after = before->splitBasicBlock(rmw, "atomic.done");
        auto loop = llvm::BasicBlock::Create(device.getContext(), "atomic.loop", before->getParent(), after);

        llvm::IRBuilder<> builder(before->getTerminator());
        auto first = builder.CreateAlignedLoad(type, pointer, rmw->getAlign(), "atomic.first");
        builder.CreateBr(loop);
        before->getTerminator()->eraseFromParent();

        builder.SetInsertPoint(loop);
        auto loaded = builder.CreatePHI(type, 2, "atomic.loaded");
        loaded->addIncoming(first, before);
        auto updated = llvm::buildAtomicRMWValue(rmw->getOperation(), builder, loaded, rmw->getValOperand());
        auto pair = builder.CreateAtomicCmpXchg(pointer, builder.CreateBitCast(loaded, bitsType),
                                                builder.CreateBitCast(updated, bitsType), rmw->getAlign(), ordering,
                                                llvm::AtomicCmpXchgInst::getStrongestFailureOrdering(ordering),
                                                rmw->getSyncScopeID());
        auto seen = builder.CreateBitCast(builder.CreateExtractValue(pair, 0), type, "atomic.seen");
        loaded->addIncoming(seen, loop);
        builder.CreateCondBr(builder.CreateExtractValue(pair, 1), after, loop);

        // the value the element had before, as atomicrmw gives it
        rmw->replaceAllUsesWith(loaded);
        rmw->eraseFromParent();
    }
}

std::unique_ptr<llvm::Module> toGenericPointers(llvm::Module &source)
{
    auto &context = source.getContext();
    auto target = std::make_unique<llvm::Module>(source.getModuleIdentifier(), context);
    target->setTargetTriple(source.getTargetTriple());
    target->setDataLayout(source.getDataLayout());

    GenericPointerTypes types(context);
    auto genericPointer = llvm::PointerType::get(context, GenericPointerTypes::genericSpace);
    llvm::ValueToValueMapTy map;

    std::vector<std::pair<llvm::GlobalVariable *, llvm::GlobalVariable *>> globals;
    for (auto &global : source.globals())
    {
        auto moved = new llvm::GlobalVariable(*target, types.remapType(global.getValueType()), global.isConstant(),
                                              global.getLinkage(), nullptr, global.getName(), nullptr,
                                              llvm::GlobalValue::NotThreadLocal, GenericPointerTypes::globalSpace);
        moved->setAlignment(global.getAlign());
        moved->setUnnamedAddr(global.getUnnamedAddr());
        map[&global] = llvm::ConstantExpr::getAddrSpaceCast(moved, genericPointer);
        globals.push_back({&global, moved});
    }

    std::vector<std::pair<llvm::Function *, llvm::Function *>> functions;
    for (auto &function : source)
    {
        auto moved = llvm::Function::Create(llvm::cast<llvm::FunctionType>(types.remapType(function.getFunctionType())),
                                            function.getLinkage(), function.getName(), target.get());
        moved->copyAttributesFrom(&function);
        // OpenCL's convention for what is not a kernel
        moved->setCallingConv(llvm::CallingConv::SPIR_FUNC);
        map[&function] = moved;
        functions.push_back({&function, moved});
    }

    for (auto [global, moved] : globals)
    {
        if (global->hasInitializer())
        {
            moved->setInitializer(llvm::MapValue(global->getInitializer(), map, llvm::RF_None, &types));
        }
    }

    for (auto [function, moved] : functions)
    {
        if (function->isDeclaration())
        {
            continue;
        }

        auto movedArg = moved->arg_begin();
        for (auto &arg : function->args())
        {
            movedArg->setName(arg.getName());
            map[&arg] = &*movedArg++;
        }

        llvm::SmallVector<llvm::ReturnInst *> returns;
        llvm::CloneFunctionInto(moved, function, map, llvm::CloneFunctionChangeType::DifferentModule, returns, "",
                                nullptr, &types);
    }

    // the cloning made every local generic: back to 0, and the generic pointer a cast of it
    llvm::SmallVector<llvm::AllocaInst *> allocas;
    for (auto &function : *target)
    {
        for (auto &inst : llvm::instructions(function))
        {
            if (auto alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst); alloca && alloca->getAddressSpace() != 0)
            {
                allocas.push_back(alloca);
            }

            if (auto call = llvm::dyn_cast<llvm::CallBase>(&inst))
            {
                call->setCallingConv(llvm::CallingConv::SPIR_FUNC);
            }
        }
    }

    for (auto alloca : allocas)
    {
        llvm::IRBuilder<> builder(alloca);
        auto local = builder.CreateAlloca(alloca->getAllocatedType(), 0u, alloca->getArraySize());
        local->setAlignment(alloca->getAlign());
        local->takeName(alloca);
        alloca->replaceAllUsesWith(builder.CreateAddrSpaceCast(local, alloca->getType()));
        alloca->eraseFromParent();
    }

    // an intrinsic overloaded on a pointer's type (llvm.memset.p0...) is another one for a generic pointer
    for (auto &function : llvm::make_early_inc_range(*target))
    {
        if (!function.isIntrinsic())
        {
            continue;
        }

        function.setCallingConv(llvm::CallingConv::C);
        if (auto remangled = llvm::Intrinsic::remangleIntrinsicFunction(&function))
        {
            function.replaceAllUsesWith(*remangled);
            function.eraseFromParent();
        }
    }

    for (auto &function : *target)
    {
        for (auto &inst : llvm::instructions(function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&inst))
            {
                if (auto callee = call->getCalledFunction(); callee && callee->isIntrinsic())
                {
                    call->setCallingConv(llvm::CallingConv::C);
                }
            }
        }
    }

    return target;
}

// ld.lld, which links AMD's object into a loadable code object
struct Lld
{
    std::string path;
    // another name of the same lld (wasm-ld, which tslang's package has for wasm): `-flavor gnu` makes it ld.lld
    bool needsGnuFlavor;
};

std::optional<Lld> findLld()
{
    if (auto fromEnv = llvm::sys::Process::GetEnv("TSLANG_LLD"); fromEnv && !fromEnv->empty())
    {
        return Lld{*fromEnv, !llvm::sys::path::stem(*fromEnv).starts_with("ld.lld")};
    }

    llvm::SmallVector<std::string> dirs;
    auto self = llvm::sys::fs::getMainExecutable(nullptr, nullptr);
    if (!self.empty())
    {
        dirs.push_back(llvm::sys::path::parent_path(self).str());
    }

    if (auto hip = llvm::sys::Process::GetEnv("HIP_PATH"); hip && !hip->empty())
    {
        llvm::SmallString<256> bin(*hip);
        llvm::sys::path::append(bin, "bin");
        dirs.push_back(bin.str().str());
    }

    llvm::SmallVector<llvm::StringRef> dirRefs(dirs.begin(), dirs.end());
    if (auto found = llvm::sys::findProgramByName("ld.lld", dirRefs))
    {
        return Lld{*found, false};
    }

    if (auto found = llvm::sys::findProgramByName("ld.lld"))
    {
        return Lld{*found, false};
    }

    // the wasm-ld tslang's package has next to tslang (or on PATH): the same lld
    for (auto name : {"wasm-ld", "lld"})
    {
        if (auto found = llvm::sys::findProgramByName(name, dirRefs))
        {
            return Lld{*found, true};
        }

        if (auto found = llvm::sys::findProgramByName(name))
        {
            return Lld{*found, true};
        }
    }

    return std::nullopt;
}

llvm::Expected<std::string> linkCodeObject(llvm::StringRef object)
{
    auto lld = findLld();
    if (!lld)
    {
        return makeError("AMD GPU code needs lld: set TSLANG_LLD, or put ld.lld (or wasm-ld) next to tslang or "
                         "on PATH (the HIP SDK has one)");
    }

    llvm::SmallString<128> objectPath;
    llvm::SmallString<128> codeObjectPath;
    if (auto ec = llvm::sys::fs::createTemporaryFile("tslang-gpu", "o", objectPath))
    {
        return makeError("cannot create a temporary file: " + ec.message());
    }

    llvm::FileRemover removeObject(objectPath);
    if (auto ec = llvm::sys::fs::createTemporaryFile("tslang-gpu", "hsaco", codeObjectPath))
    {
        return makeError("cannot create a temporary file: " + ec.message());
    }

    llvm::FileRemover removeCodeObject(codeObjectPath);
    {
        std::error_code ec;
        llvm::raw_fd_ostream out(objectPath, ec, llvm::sys::fs::OF_None);
        if (ec)
        {
            return makeError("cannot write " + objectPath + ": " + ec.message());
        }

        out << object;
    }

    // `-flavor` has to come first
    llvm::SmallVector<llvm::StringRef> args{lld->path};
    if (lld->needsGnuFlavor)
    {
        args.append({"-flavor", "gnu"});
    }

    args.append({"-shared", "--no-undefined", "-o", codeObjectPath, objectPath});
    std::string message;
    if (auto rc = llvm::sys::ExecuteAndWait(lld->path, args, std::nullopt, {}, 0, 0, &message); rc != 0)
    {
        return makeError("lld (" + lld->path + ") could not link the AMD code object" +
                         (message.empty() ? "" : ": " + message));
    }

    auto codeObject = llvm::MemoryBuffer::getFile(codeObjectPath);
    if (!codeObject)
    {
        return makeError("cannot read " + codeObjectPath + ": " + codeObject.getError().message());
    }

    return (*codeObject)->getBuffer().str();
}

// The library's Math functions (`double @Math.sqrt(double)`, in the default library) are not on the GPU. Those
// every GPU backend has an instruction or an exact expansion for become that, with JavaScript's semantics; sin,
// exp, pow and the like are the GPU Math library's (linkMathLibrary); the rest (random; min/max, whose arguments
// come in an array on the heap) stay calls, which the kernel subset refuses by name.
void inlineMathFunctions(llvm::Module &device)
{
    auto unary = [](llvm::Intrinsic::ID id) {
        return [id](llvm::IRBuilder<> &builder, llvm::Value *v) -> llvm::Value * {
            return builder.CreateUnaryIntrinsic(id, v);
        };
    };

    std::map<std::string, std::function<llvm::Value *(llvm::IRBuilder<> &, llvm::Value *)>> expansions{
        {"Math.sqrt", unary(llvm::Intrinsic::sqrt)},
        {"Math.abs", unary(llvm::Intrinsic::fabs)},
        {"Math.floor", unary(llvm::Intrinsic::floor)},
        // -0 for a v in (-1, -0], which Intel's ceil gives as 0: v's sign is ceil(v)'s for every v
        {"Math.ceil",
         [](llvm::IRBuilder<> &builder, llvm::Value *v) -> llvm::Value * {
             return builder.CreateBinaryIntrinsic(llvm::Intrinsic::copysign,
                                                  builder.CreateUnaryIntrinsic(llvm::Intrinsic::ceil, v), v);
         }},
        {"Math.trunc", unary(llvm::Intrinsic::trunc)},
        // halves up: floor(v), plus one when what it dropped is .5 or more; -0 for a v in [-0.5, -0]
        {"Math.round",
         [](llvm::IRBuilder<> &builder, llvm::Value *v) -> llvm::Value * {
             auto down = builder.CreateUnaryIntrinsic(llvm::Intrinsic::floor, v);
             auto dropped = builder.CreateFSub(v, down);
             auto half = llvm::ConstantFP::get(v->getType(), 0.5);
             auto one = llvm::ConstantFP::get(v->getType(), 1.0);
             auto rounded = builder.CreateSelect(builder.CreateFCmpOGE(dropped, half), builder.CreateFAdd(down, one), down);
             auto zero = llvm::ConstantFP::get(v->getType(), 0.0);
             return builder.CreateSelect(builder.CreateFCmpOEQ(rounded, zero),
                                         builder.CreateBinaryIntrinsic(llvm::Intrinsic::copysign, rounded, v), rounded);
         }},
        // 1, -1, or v itself (0, -0, NaN)
        {"Math.sign",
         [](llvm::IRBuilder<> &builder, llvm::Value *v) -> llvm::Value * {
             auto zero = llvm::ConstantFP::get(v->getType(), 0.0);
             auto one = llvm::ConstantFP::get(v->getType(), 1.0);
             auto minusOne = llvm::ConstantFP::get(v->getType(), -1.0);
             return builder.CreateSelect(builder.CreateFCmpOGT(v, zero), one,
                                         builder.CreateSelect(builder.CreateFCmpOLT(v, zero), minusOne, v));
         }},
        // to the nearest float and back
        {"Math.fround",
         [](llvm::IRBuilder<> &builder, llvm::Value *v) -> llvm::Value * {
             return builder.CreateFPExt(builder.CreateFPTrunc(v, builder.getFloatTy()), v->getType());
         }},
    };

    for (auto &[name, expand] : expansions)
    {
        auto function = device.getFunction(name);
        if (!function || !function->isDeclaration() || function->arg_size() != 1 ||
            !function->getReturnType()->isDoubleTy() || !function->getArg(0)->getType()->isDoubleTy())
        {
            continue;
        }

        for (auto user : llvm::make_early_inc_range(function->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallInst>(user);
            if (!call || call->getCalledFunction() != function)
            {
                continue;
            }

            llvm::IRBuilder<> builder(call);
            auto arg = call->getArgOperand(0);

            // a `float` made a number for the call: worked out as a float, so that a kernel on float[] needs no
            // 64-bit floats (most Intel GPUs have none, and NVIDIA's are slow). Exact for all of these but sqrt,
            // whose float result is the double one rounded only when that goes back to a float anyway
            auto widened = llvm::dyn_cast<llvm::FPExtInst>(arg);
            if (widened && widened->getSrcTy()->isFloatTy())
            {
                auto narrow = widened->getOperand(0);
                if (name != "Math.sqrt")
                {
                    call->replaceAllUsesWith(builder.CreateFPExt(expand(builder, narrow), call->getType()));
                    call->eraseFromParent();
                    continue;
                }

                auto backToFloat = llvm::all_of(call->users(), [](llvm::User *callUser) {
                    auto truncation = llvm::dyn_cast<llvm::FPTruncInst>(callUser);
                    return truncation && truncation->getDestTy()->isFloatTy();
                });
                if (backToFloat && !call->use_empty())
                {
                    auto root = expand(builder, narrow);
                    for (auto callUser : llvm::make_early_inc_range(call->users()))
                    {
                        auto truncation = llvm::cast<llvm::Instruction>(callUser);
                        truncation->replaceAllUsesWith(root);
                        truncation->eraseFromParent();
                    }
                    call->eraseFromParent();
                    continue;
                }
            }

            call->replaceAllUsesWith(expand(builder, arg));
            call->eraseFromParent();
        }
    }
}

// The Math functions the GPU's Math library has (gpumath/gpumath.c, Sun's fdlibm compiled to IR): Math.<name> is
// tslang_gpu_<name> there, and tslang_gpu_<name>f its float version
const char *const libraryMathNames[] = {"sin",   "cos",   "tan",   "asin", "acos",  "atan", "atan2",
                                        "sinh",  "cosh",  "tanh",  "asinh", "acosh", "atanh", "exp",
                                        "expm1", "log",   "log2",  "log10", "log1p", "pow",  "cbrt"};

#define GPUMATH_PREFIX ".gpumath."

// Each call of one of those (`double @Math.sin(double)`, the default library's, which the GPU does not have) becomes
// a call of the library's function, and the library is linked in: only what the calls reach, under names of its
// own (.gpumath.*), so that nothing of the program's is taken for it. The float version when the arguments are
// floats made numbers (or constants a float holds exactly: Math.pow(x, 2)) and the result goes straight back to a
// float: the kernel then needs no 64-bit floats, which most Intel GPUs lack. Its result is the float function's,
// within an ulp or two of the double one rounded.
llvm::Error linkMathLibrary(llvm::Module &device)
{
    auto &context = device.getContext();
    auto narrowed = [&](llvm::Value *arg) -> llvm::Value * {
        if (auto widened = llvm::dyn_cast<llvm::FPExtInst>(arg); widened && widened->getSrcTy()->isFloatTy())
        {
            return widened->getOperand(0);
        }

        if (auto constant = llvm::dyn_cast<llvm::ConstantFP>(arg))
        {
            auto value = constant->getValueAPF();
            bool lost = false;
            if (value.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &lost) ==
                    llvm::APFloat::opOK &&
                !lost)
            {
                return llvm::ConstantFP::get(context, value);
            }
        }

        return nullptr;
    };

    auto used = false;
    for (auto name : libraryMathNames)
    {
        auto function = device.getFunction(std::string("Math.") + name);
        if (!function || !function->isDeclaration() || !function->getReturnType()->isDoubleTy() ||
            !llvm::all_of(function->args(), [](llvm::Argument &arg) { return arg.getType()->isDoubleTy(); }))
        {
            continue;
        }

        for (auto user : llvm::make_early_inc_range(function->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallInst>(user);
            if (!call || call->getCalledFunction() != function)
            {
                continue;
            }

            llvm::IRBuilder<> builder(call);
            llvm::SmallVector<llvm::Value *> floatArgs;
            auto floats = !call->use_empty();
            for (auto &arg : call->args())
            {
                auto narrow = floats ? narrowed(arg) : nullptr;
                if (!narrow)
                {
                    floats = false;
                    break;
                }

                floatArgs.push_back(narrow);
            }

            floats = floats && llvm::all_of(call->users(), [](llvm::User *callUser) {
                auto truncation = llvm::dyn_cast<llvm::FPTruncInst>(callUser);
                return truncation && truncation->getDestTy()->isFloatTy();
            });

            if (floats)
            {
                llvm::SmallVector<llvm::Type *> floatTypes(floatArgs.size(), builder.getFloatTy());
                auto callee = device.getOrInsertFunction(GPUMATH_PREFIX "tslang_gpu_" + std::string(name) + "f",
                                                         llvm::FunctionType::get(builder.getFloatTy(), floatTypes, false));
                auto result = builder.CreateCall(callee, floatArgs);
                for (auto callUser : llvm::make_early_inc_range(call->users()))
                {
                    auto truncation = llvm::cast<llvm::Instruction>(callUser);
                    truncation->replaceAllUsesWith(result);
                    truncation->eraseFromParent();
                }
            }
            else
            {
                auto callee =
                    device.getOrInsertFunction(GPUMATH_PREFIX "tslang_gpu_" + std::string(name), function->getFunctionType());
                llvm::SmallVector<llvm::Value *> args(call->args());
                call->replaceAllUsesWith(builder.CreateCall(callee, args));
            }

            call->eraseFromParent();
            used = true;
        }
    }

    if (!used)
    {
        return llvm::Error::success();
    }

    llvm::SMDiagnostic diagnostic;
    auto library = llvm::parseAssemblyString(
        llvm::StringRef(reinterpret_cast<const char *>(gpumathIr), sizeof(gpumathIr) - 1), diagnostic, context);
    if (!library)
    {
        return makeError("the GPU's Math library does not read: " + diagnostic.getMessage());
    }

    library->setTargetTriple(device.getTargetTriple());
    library->setDataLayout(device.getDataLayout());
    // its own names; only its entry points are for the kernels to call
    for (auto &function : *library)
    {
        if (function.isDeclaration())
        {
            continue;
        }

        auto entry = function.getName().starts_with("tslang_gpu_");
        function.setName(GPUMATH_PREFIX + function.getName());
        if (!entry)
        {
            function.setLinkage(llvm::GlobalValue::InternalLinkage);
        }
    }

    for (auto &global : library->globals())
    {
        if (!global.isDeclaration())
        {
            global.setName(GPUMATH_PREFIX + global.getName());
            global.setLinkage(llvm::GlobalValue::InternalLinkage);
        }
    }

    if (llvm::Linker::linkModules(device, std::move(library), llvm::Linker::Flags::LinkOnlyNeeded))
    {
        return makeError("the GPU's Math library could not be linked into the kernels");
    }

    return llvm::Error::success();
}

#define GPUMATMUL_PREFIX ".gpumm."

// gpuMatMul's kernels (MATMUL_STUB_PREFIX): each call of a stub `__tslang_gpu_matmul|<T>|<form>|<acc>(c, a, b, m, n,
// k)` becomes a call of the generated kernel `tslang_gpumm_<T>_<form>[_acc](C, A, B, m, n, k)` (gpumatmul/; a form
// small_<form> is the kernel for few rows, which waits at the block's barrier and has shared memory), given
// the arrays' data pointers (an array header's first field); then gpumatmul.ll is linked in, only what is called,
// under names of its own. The generated code takes its thread and block ids from the block builtins' stubs, which
// lowerBlockBuiltins makes the GPU's own for each kind of GPU, as for the kernels' own code.
llvm::Error linkMatMulLibrary(llvm::Module &device)
{
    auto &context = device.getContext();
    llvm::SmallVector<llvm::Function *> stubs;
    for (auto &function : device)
    {
        if (function.isDeclaration() && function.getName().starts_with(MATMUL_STUB_PREFIX))
        {
            stubs.push_back(&function);
        }
    }

    if (stubs.empty())
    {
        return llvm::Error::success();
    }

    auto ptr = llvm::PointerType::get(context, 0);
    auto i32 = llvm::Type::getInt32Ty(context);
    auto calleeType = llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr, ptr, ptr, i32, i32, i32}, false);
    for (auto stub : stubs)
    {
        llvm::SmallVector<llvm::StringRef> parts;
        stub->getName().split(parts, '|');
        // the form: nn, nt or tn, or small_ and one of them (the kernel for few rows of C)
        auto form = parts.size() == 4 ? parts[2] : llvm::StringRef();
        form.consume_front("small_");
        if (parts.size() != 4 || (parts[1] != "f32" && parts[1] != "f64") ||
            (form != "nn" && form != "nt" && form != "tn") || (parts[3] != "0" && parts[3] != "1") ||
            stub->arg_size() != 6)
        {
            return makeError("bad gpuMatMul stub " + stub->getName());
        }

        auto entry =
            (GPUMATMUL_PREFIX "tslang_gpumm_" + parts[1] + "_" + parts[2] + (parts[3] == "1" ? "_acc" : "")).str();
        auto callee = device.getOrInsertFunction(entry, calleeType);
        for (auto user : llvm::make_early_inc_range(stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call || call->getCalledOperand() != stub)
            {
                return makeError("gpuMatMul's stub is used other than called");
            }

            llvm::IRBuilder<> builder(call);
            llvm::SmallVector<llvm::Value *> args;
            for (unsigned index = 0; index < 3; index++)
            {
                // the array's header: its data pointer first
                args.push_back(builder.CreateLoad(ptr, call->getArgOperand(index)));
            }

            for (unsigned index = 3; index < 6; index++)
            {
                args.push_back(builder.CreateSExtOrTrunc(call->getArgOperand(index), i32));
            }

            auto replacement = builder.CreateCall(callee, args);
            replacement->setDebugLoc(call->getDebugLoc());
            call->eraseFromParent();
        }

        stub->eraseFromParent();
    }

    llvm::SMDiagnostic diagnostic;
    auto library = llvm::parseAssemblyString(
        llvm::StringRef(reinterpret_cast<const char *>(gpumatmulIr), sizeof(gpumatmulIr) - 1), diagnostic, context);
    if (!library)
    {
        return makeError("gpuMatMul's kernels do not read: " + diagnostic.getMessage());
    }

    library->setTargetTriple(device.getTargetTriple());
    library->setDataLayout(device.getDataLayout());
    // its own names; only its entry points are for the kernels to call (the block builtins' stubs it declares are
    // the device module's)
    for (auto &function : *library)
    {
        if (function.isDeclaration())
        {
            continue;
        }

        auto entry = function.getName().starts_with("tslang_gpumm_");
        function.setName(GPUMATMUL_PREFIX + function.getName());
        if (!entry)
        {
            function.setLinkage(llvm::GlobalValue::InternalLinkage);
        }
    }

    for (auto &global : library->globals())
    {
        if (!global.isDeclaration())
        {
            global.setName(GPUMATMUL_PREFIX + global.getName());
            global.setLinkage(llvm::GlobalValue::InternalLinkage);
        }
    }

    if (llvm::Linker::linkModules(device, std::move(library), llvm::Linker::Flags::LinkOnlyNeeded))
    {
        return makeError("gpuMatMul's kernels could not be linked into the program's");
    }

    // the entry points: the kernels' own functions now
    for (auto &function : device)
    {
        if (!function.isDeclaration() && function.getName().starts_with(GPUMATMUL_PREFIX "tslang_gpumm_"))
        {
            function.setLinkage(llvm::GlobalValue::InternalLinkage);
        }
    }

    return llvm::Error::success();
}

// What a kernel's code asks of the GPU in the string attribute `name` (gpuMatMul's kernels, gpumatmul.ll), from the
// first function the kernel reaches that says it; empty when none does:
// - "tslang-amd-waves-per-eu": the waves per AMD SIMD (the fewest wanted, then the most). LLVM otherwise packs the
//   registers for as many waves as fit, and with fewer registers to choose from pairs fewer multiply-adds into
//   RDNA's two-at-once instructions (v_dual_fmac): a·b ran at 60% speed on an RX 7900 XTX.
// - "tslang-intel-sub-group-size": the subgroup of an Intel kernel (8 instead of 16): a value of each lane takes one
//   of a thread's 128 registers at 8 and two at 16, and the tiles' 64 sums spilled to memory at 16.
std::string kernelCodeAttribute(llvm::Function *kernel, llvm::StringRef name)
{
    llvm::SmallVector<llvm::Function *> work{kernel};
    llvm::SmallPtrSet<llvm::Function *, 16> seen{kernel};
    while (!work.empty())
    {
        auto function = work.pop_back_val();
        if (auto value = function->getFnAttribute(name); value.isStringAttribute())
        {
            return value.getValueAsString().str();
        }

        for (auto &instruction : llvm::instructions(*function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
            {
                auto callee = call->getCalledFunction();
                if (callee && !callee->isDeclaration() && seen.insert(callee).second)
                {
                    work.push_back(callee);
                }
            }
        }
    }

    return {};
}

// Whether an integer only reaches comparisons, through bitwise and arithmetic operations (never back to a pointer)
bool onlyCompared(llvm::Value *integer)
{
    llvm::SmallVector<llvm::Value *> work{integer};
    llvm::SmallPtrSet<llvm::Value *, 8> seen;
    while (!work.empty())
    {
        auto value = work.pop_back_val();
        if (!seen.insert(value).second)
        {
            continue;
        }

        for (auto user : value->users())
        {
            if (llvm::isa<llvm::ICmpInst>(user))
            {
                continue;
            }

            if (!llvm::isa<llvm::BinaryOperator, llvm::TruncInst, llvm::ZExtInst, llvm::SExtInst>(user))
            {
                return false;
            }

            work.push_back(user);
        }
    }

    return true;
}

// Whether a kernel may write the elements of the array its parameter `header` points at: what its code does with
// the header and with the data pointer read from it, after optimization (so through its locals and the helpers
// inlined into it). Anything this does not follow (a call it passes either to, a store of either somewhere, a
// write to the header) counts as a write.
bool mayWriteElements(llvm::Argument *header)
{
    enum Level
    {
        Header,
        Elements
    };
    llvm::SmallVector<std::pair<llvm::Value *, Level>> work{{header, Header}};
    llvm::SmallPtrSet<llvm::Value *, 16> seen;
    while (!work.empty())
    {
        auto [value, level] = work.pop_back_val();
        if (!seen.insert(value).second)
        {
            continue;
        }

        for (auto user : value->users())
        {
            if (llvm::isa<llvm::GetElementPtrInst, llvm::BitCastInst, llvm::AddrSpaceCastInst, llvm::PHINode,
                          llvm::SelectInst, llvm::FreezeInst>(user))
            {
                work.push_back({user, level});
            }
            else if (auto load = llvm::dyn_cast<llvm::LoadInst>(user))
            {
                // the header's data pointer: what is reached through it is the elements
                if (level == Header && load->getType()->isPointerTy())
                {
                    work.push_back({load, Elements});
                }
            }
            else if (llvm::isa<llvm::StoreInst>(user))
            {
                // a write through it, or the pointer itself stored somewhere
                return true;
            }
            else if (llvm::isa<llvm::ICmpInst>(user))
            {
                // compared (with null, with another pointer): neither read nor written
            }
            else if (llvm::isa<llvm::PtrToIntInst>(user) && onlyCompared(user))
            {
                // its address only tested (gpuMatMul's kernels: whether the rows are 16-byte aligned)
            }
            else if (auto call = llvm::dyn_cast<llvm::CallBase>(user);
                     call && level == Elements && !llvm::isa<llvm::IntrinsicInst>(user) &&
                     llvm::all_of(call->args(), [&](const llvm::Use &arg) {
                         return arg.get() != value || call->onlyReadsMemory(call->getArgOperandNo(&arg));
                     }))
            {
                // given to a function that only reads through it (gpuMatMul's kernels' a and b: linkMatMulLibrary)
            }
            else if (auto intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(user))
            {
                switch (intrinsic->getIntrinsicID())
                {
                case llvm::Intrinsic::lifetime_start:
                case llvm::Intrinsic::lifetime_end:
                case llvm::Intrinsic::assume:
                // loads of some elements (gpuMatMul's kernels' edges)
                case llvm::Intrinsic::masked_load:
                case llvm::Intrinsic::masked_gather:
                    break;
                case llvm::Intrinsic::memcpy:
                case llvm::Intrinsic::memmove:
                    // read from, as the source; written, as the destination
                    if (intrinsic->getArgOperand(0) == value)
                    {
                        return true;
                    }
                    break;
                default:
                    return true;
                }
            }
            else
            {
                return true;
            }
        }
    }

    return false;
}

// `value` as the kernel's index times a number of bytes (`i`, `sext i`, `i * 8`, `i << 3`): that number, or 0
uint64_t indexScale(llvm::Value *value, llvm::Argument *index)
{
    uint64_t scale = 1;
    while (true)
    {
        if (value == index)
        {
            return scale;
        }

        auto instruction = llvm::dyn_cast<llvm::Instruction>(value);
        if (!instruction)
        {
            return 0;
        }

        if (llvm::isa<llvm::SExtInst, llvm::ZExtInst>(instruction))
        {
            value = instruction->getOperand(0);
            continue;
        }

        auto constant = llvm::dyn_cast_or_null<llvm::ConstantInt>(
            instruction->getNumOperands() == 2 ? instruction->getOperand(1) : nullptr);
        if (!constant || constant->getZExtValue() > 0xffff)
        {
            return 0;
        }

        if (instruction->getOpcode() == llvm::Instruction::Mul)
        {
            scale *= constant->getZExtValue();
        }
        else if (instruction->getOpcode() == llvm::Instruction::Shl)
        {
            scale <<= constant->getZExtValue();
        }
        else
        {
            return 0;
        }

        value = instruction->getOperand(0);
    }
}

// a value with its sign or zero extensions taken off
static llvm::Value *withoutExtension(llvm::Value *value)
{
    while (llvm::isa<llvm::SExtInst, llvm::ZExtInst>(value))
    {
        value = llvm::cast<llvm::Instruction>(value)->getOperand(0);
    }

    return value;
}

// `value` as a grid's element index times a number of bytes (`(y * w + x) * 8`, x and y the kernel's first two
// parameters, w an integer one of the others): that number, and w; or 0
uint64_t gridIndexScale(llvm::Value *value, llvm::Function *kernel, llvm::Argument *&width)
{
    uint64_t scale = 1;
    while (true)
    {
        value = withoutExtension(value);
        auto instruction = llvm::dyn_cast<llvm::BinaryOperator>(value);
        auto constant = instruction ? llvm::dyn_cast<llvm::ConstantInt>(instruction->getOperand(1)) : nullptr;
        if (!constant || constant->getZExtValue() > 0xffff)
        {
            break;
        }

        if (instruction->getOpcode() == llvm::Instruction::Mul)
        {
            scale *= constant->getZExtValue();
        }
        else if (instruction->getOpcode() == llvm::Instruction::Shl)
        {
            scale <<= constant->getZExtValue();
        }
        else
        {
            break;
        }

        value = instruction->getOperand(0);
    }

    auto add = llvm::dyn_cast<llvm::BinaryOperator>(value);
    if (!add || add->getOpcode() != llvm::Instruction::Add)
    {
        return 0;
    }

    auto x = kernel->getArg(0);
    auto y = kernel->getArg(1);
    for (unsigned side = 0; side < 2; side++)
    {
        auto product = llvm::dyn_cast<llvm::BinaryOperator>(withoutExtension(add->getOperand(1 - side)));
        if (withoutExtension(add->getOperand(side)) != x || !product || product->getOpcode() != llvm::Instruction::Mul)
        {
            continue;
        }

        for (unsigned factor = 0; factor < 2; factor++)
        {
            auto w = llvm::dyn_cast<llvm::Argument>(withoutExtension(product->getOperand(1 - factor)));
            if (withoutExtension(product->getOperand(factor)) == y && w && w->getArgNo() > 1 &&
                w->getType()->isIntegerTy())
            {
                width = w;
                return scale;
            }
        }
    }

    return 0;
}

// Whether a kernel writes the element of its own index (`a[i] = ...`, i the kernel's first parameter; on a grid of
// two dimensions `a[y * w + x] = ...`, `width` then w) of the array its parameter `header` points at on every way
// through it, and reads none of its elements: the size of the elements it writes so (all its stores into the array
// being those), or 0. A launch of at least as many threads as the array has elements then writes every one of them
// (on a grid, one whose width is w), and the array need not be copied to the GPU first.
uint64_t writesEveryElement(llvm::Argument *header, bool grid, llvm::Argument *&width)
{
    auto kernel = header->getParent();
    auto index = kernel->getArg(0);
    width = nullptr;
    auto &layout = kernel->getParent()->getDataLayout();
    enum Level
    {
        Header,
        Elements
    };
    llvm::SmallVector<std::pair<llvm::Value *, Level>> work{{header, Header}};
    llvm::SmallPtrSet<llvm::Value *, 16> seen;
    llvm::SmallPtrSet<llvm::BasicBlock *, 8> writing;
    uint64_t written = 0;
    while (!work.empty())
    {
        auto [value, level] = work.pop_back_val();
        if (!seen.insert(value).second)
        {
            continue;
        }

        for (auto user : value->users())
        {
            if (llvm::isa<llvm::BitCastInst, llvm::AddrSpaceCastInst, llvm::FreezeInst>(user))
            {
                work.push_back({user, level});
            }
            else if (llvm::isa<llvm::PHINode, llvm::SelectInst>(user))
            {
                // (the empty array put for a null one: a constant)
                auto merged = llvm::cast<llvm::Instruction>(user);
                for (auto &operand : merged->operands())
                {
                    if (operand.get() != value && !llvm::isa<llvm::Constant>(operand.get()) &&
                        !(llvm::isa<llvm::SelectInst>(merged) && operand.getOperandNo() == 0))
                    {
                        return 0;
                    }
                }

                work.push_back({user, level});
            }
            else if (llvm::isa<llvm::ICmpInst>(user))
            {
            }
            else if (auto load = llvm::dyn_cast<llvm::LoadInst>(user))
            {
                // the header's fields: the data pointer leads to the elements, the length is only read; an element
                // read is a read
                if (level != Header)
                {
                    return 0;
                }

                if (load->getType()->isPointerTy())
                {
                    work.push_back({load, Elements});
                }
            }
            else if (auto gep = llvm::dyn_cast<llvm::GetElementPtrInst>(user))
            {
                if (level == Header)
                {
                    // a field of the header: its length, its capacity
                    if (!gep->hasAllConstantIndices())
                    {
                        return 0;
                    }

                    work.push_back({gep, Header});
                    continue;
                }

                // the element of the kernel's index, written whole and nothing else done with it
                if (gep->getPointerOperand() != value || gep->getNumIndices() != 1)
                {
                    return 0;
                }

                llvm::Argument *gepWidth = nullptr;
                auto scale = (grid ? gridIndexScale(gep->getOperand(1), kernel, gepWidth)
                                   : indexScale(gep->getOperand(1), index)) *
                             layout.getTypeAllocSize(gep->getSourceElementType()).getFixedValue();
                if (grid && (scale == 0 || (width && gepWidth != width)))
                {
                    return 0;
                }

                width = gepWidth;
                if (scale == 0 || (written && scale != written))
                {
                    return 0;
                }

                for (auto elementUser : gep->users())
                {
                    auto store = llvm::dyn_cast<llvm::StoreInst>(elementUser);
                    if (!store || store->getPointerOperand() != gep || store->getValueOperand() == gep ||
                        layout.getTypeStoreSize(store->getValueOperand()->getType()).getFixedValue() != scale)
                    {
                        return 0;
                    }

                    writing.insert(store->getParent());
                }

                written = scale;
            }
            else
            {
                return 0;
            }
        }
    }

    if (!written)
    {
        return 0;
    }

    // every way from the kernel's start to a return passes a block that writes it, or one that records a fault (an
    // index past the end: the program stops, the array is not used)
    auto faults = [](llvm::BasicBlock *block) {
        for (auto &instruction : *block)
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(&instruction);
            auto callee = call ? call->getCalledFunction() : nullptr;
            if (callee && callee->getName() == FAULT_RECORD_FUNCTION)
            {
                return true;
            }

            // the call inlined: the fault taken (the first thread's) in the fault record
            auto taken = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&instruction);
            auto record = taken ? llvm::dyn_cast<llvm::GlobalVariable>(taken->getPointerOperand()) : nullptr;
            if (record && record->getName() == FAULT_GLOBAL)
            {
                return true;
            }
        }

        return false;
    };
    llvm::SmallVector<llvm::BasicBlock *> blocks{&kernel->getEntryBlock()};
    llvm::SmallPtrSet<llvm::BasicBlock *, 32> visited;
    while (!blocks.empty())
    {
        auto block = blocks.pop_back_val();
        if (!visited.insert(block).second || writing.count(block) || faults(block))
        {
            continue;
        }

        if (llvm::isa<llvm::ReturnInst>(block->getTerminator()))
        {
            return 0;
        }

        for (auto successor : llvm::successors(block))
        {
            blocks.push_back(successor);
        }
    }

    return written;
}

struct ArrayUse
{
    // the kernel never writes its elements: they need not come back from the GPU
    bool readOnly = false;
    // writesEveryElement's, as a kernel of one index and as one of a grid of two (with the width parameter's number)
    uint64_t writesEvery = 0;
    uint64_t gridWritesEvery = 0;
    unsigned gridWidth = 0;
};

// per kernel, per argument after the index: what the kernel does with that array's elements
std::map<std::string, std::vector<ArrayUse>> findArrayUses(const llvm::Module &prepared,
                                                           const std::set<std::string> &kernelNames)
{
    // optimized, so the arguments are followed through the code as it ends up and not through the locals it
    // starts with; the kernels are external here, so they keep their parameters
    auto module = llvm::CloneModule(prepared);
    {
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;
        llvm::PassBuilder passBuilder;
        passBuilder.registerModuleAnalyses(mam);
        passBuilder.registerCGSCCAnalyses(cgam);
        passBuilder.registerFunctionAnalyses(fam);
        passBuilder.registerLoopAnalyses(lam);
        passBuilder.crossRegisterProxies(lam, fam, cgam, mam);
        passBuilder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2).run(*module, mam);
    }

    std::map<std::string, std::vector<ArrayUse>> uses;
    for (auto &kernelName : kernelNames)
    {
        auto kernel = module->getFunction(kernelName);
        auto &arrays = uses[kernelName];
        for (auto &arg : llvm::drop_begin(kernel->args()))
        {
            ArrayUse use;
            if (arg.getType()->isPointerTy())
            {
                use.readOnly = !mayWriteElements(&arg);
                llvm::Argument *width = nullptr;
                use.writesEvery = use.readOnly ? 0 : writesEveryElement(&arg, false, width);
                if (!use.readOnly && kernel->arg_size() > 2 && kernel->getArg(1)->getType()->isIntegerTy())
                {
                    use.gridWritesEvery = writesEveryElement(&arg, true, width);
                    use.gridWidth = use.gridWritesEvery && width ? width->getArgNo() : 0;
                    if (!use.gridWidth)
                    {
                        use.gridWritesEvery = 0;
                    }
                }
            }

            arrays.push_back(use);
        }
    }

    return uses;
}

// the functions defined in the module that `roots` call, themselves and on through what they call
std::set<llvm::Function *> reachedFrom(llvm::ArrayRef<llvm::Function *> roots)
{
    std::set<llvm::Function *> reached;
    llvm::SmallVector<llvm::Function *> work(roots.begin(), roots.end());
    while (!work.empty())
    {
        auto current = work.pop_back_val();
        if (current->isDeclaration() || !reached.insert(current).second)
        {
            continue;
        }

        for (auto &instruction : llvm::instructions(*current))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
            {
                if (auto callee = llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts()))
                {
                    work.push_back(callee);
                }
            }
        }
    }

    return reached;
}

// the work-group (shared) arrays that the kernels which reach `function` use, there or in what they call
std::vector<llvm::GlobalVariable *> sharedArraysReaching(llvm::Module &device, llvm::Function *function)
{
    std::set<llvm::GlobalVariable *> found;
    for (auto &entry : device)
    {
        if (entry.isDeclaration() || entry.getCallingConv() != llvm::CallingConv::SPIR_KERNEL)
        {
            continue;
        }

        auto reached = reachedFrom({&entry});
        if (!reached.count(function))
        {
            continue;
        }

        llvm::SmallVector<llvm::Value *> work;
        llvm::SmallPtrSet<llvm::Value *, 32> seen;
        for (auto reachedFunction : reached)
        {
            for (auto &instruction : llvm::instructions(*reachedFunction))
            {
                for (auto &operand : instruction.operands())
                {
                    if (llvm::isa<llvm::Constant>(operand))
                    {
                        work.push_back(operand);
                    }
                }
            }
        }

        while (!work.empty())
        {
            auto value = work.pop_back_val();
            if (!seen.insert(value).second)
            {
                continue;
            }

            if (auto global = llvm::dyn_cast<llvm::GlobalVariable>(value))
            {
                if (global->getAddressSpace() == 3)
                {
                    found.insert(global);
                }
            }
            else if (auto constant = llvm::dyn_cast<llvm::ConstantExpr>(value))
            {
                for (auto &operand : constant->operands())
                {
                    work.push_back(operand);
                }
            }
        }
    }

    // in the order of their names, so that the code is the same from one compile to the next
    std::vector<llvm::GlobalVariable *> arrays(found.begin(), found.end());
    llvm::sort(arrays, [](auto left, auto right) { return left->getName() < right->getName(); });
    return arrays;
}

// an array's { data, length, capacity } header, as LowerToLLVM makes it
bool isArrayHeader(llvm::Type *type)
{
    auto structType = llvm::dyn_cast<llvm::StructType>(type);
    return structType && structType->getNumElements() == 3 && structType->getElementType(0)->isPointerTy() &&
           structType->getElementType(1)->isIntegerTy(64) && structType->getElementType(2)->isIntegerTy(64);
}

// An element of an array (or a field of one) that `pointer` points at, as LowerToLLVM makes the access: `gep T,
// data, index`, data loaded from the header's first field (`load (gep { ptr, i64, i64 }, header, 0, 0)`), and a
// tuple element's field `gep S, element, 0, field` (fields of fields too). The header, the data and the element.
struct ElementAccess
{
    llvm::Value *header;
    llvm::LoadInst *data;
    llvm::GetElementPtrInst *element;
};

std::optional<ElementAccess> matchElementAccess(llvm::Value *pointer)
{
    while (auto field = llvm::dyn_cast<llvm::GetElementPtrInst>(pointer))
    {
        auto first = field->getNumIndices() >= 2 ? llvm::dyn_cast<llvm::ConstantInt>(*field->idx_begin()) : nullptr;
        if (!first || !first->isZero() || !field->getSourceElementType()->isStructTy() ||
            isArrayHeader(field->getSourceElementType()))
        {
            break;
        }

        pointer = field->getPointerOperand();
    }

    auto element = llvm::dyn_cast<llvm::GetElementPtrInst>(pointer);
    if (!element || element->getNumIndices() != 1)
    {
        return std::nullopt;
    }

    auto data = llvm::dyn_cast<llvm::LoadInst>(element->getPointerOperand());
    if (!data || !data->getType()->isPointerTy())
    {
        return std::nullopt;
    }

    auto dataField = llvm::dyn_cast<llvm::GetElementPtrInst>(data->getPointerOperand());
    if (!dataField || !isArrayHeader(dataField->getSourceElementType()) || dataField->getNumIndices() != 2 ||
        !dataField->hasAllZeroIndices())
    {
        return std::nullopt;
    }

    return ElementAccess{dataField->getPointerOperand(), data, element};
}

// A kernel that waits at gpuBarrier runs on every thread of its blocks, the last block's past n too (a barrier is
// reached by all of a block's threads, or it waits for ever). So that it need not check i < n itself, its array
// accesses are guarded, in it and in what it calls (docs/gpu.md):
//   a read past the array's end gives 0, so a thread past n that reads a[i] for its tile reads 0, and one that
//     reads an element that is there (another index) reads it
//   a write (an Atomics too) past the array's end is dropped, and so is a write of a thread past n to the GPU's
//     arrays; its writes to the block's shared memory are not, as its part of a tile is the block's
// An access is an element of an array's { data, length, capacity } header: the pointer `gep T, data, index`, data
// loaded from the header's first field, as LowerToLLVM makes it (this runs before any optimization). Whether the
// thread runs for an index below n is its launch entry's to say: each function the barrier kernels reach is
// cloned with a parameter of its own more, `active` (an i1, last), which it passes on to what it calls, and the
// kernel itself is that clone, marked ACTIVE_ATTR, whose entry gives it (compileForTarget); the functions as they
// were stay for the other kernels. Whether the array is in shared memory (IS_SHARED_STUB) is asked of the pointer
// on the GPU, as a function may be given either, lowered per GPU (lowerBlockBuiltins). The writes past an array's
// end that grow it on the CPU are dropped here, not trapped (prepareDeviceModule).
// What a read the guards skip (or move past the end) gives: 0, and for an element of an array of class objects (a
// pointer), a zeroed object of the GPU's own rather than null, so that the kernel's use of its fields after it
// reads and writes there instead of faulting the GPU before the runtime can say what happened. Many threads may
// write it at once: what it then holds is never read back.
llvm::Value *skippedRead(llvm::Module &device, llvm::Type *type)
{
    if (!type->isPointerTy())
    {
        return llvm::Constant::getNullValue(type);
    }

    auto dummy = device.getGlobalVariable(DUMMY_OBJECT, true);
    if (!dummy)
    {
        auto dummyType = llvm::ArrayType::get(llvm::Type::getInt8Ty(device.getContext()), DUMMY_OBJECT_BYTES);
        dummy = new llvm::GlobalVariable(device, dummyType, false, llvm::GlobalValue::InternalLinkage,
                                         llvm::ConstantAggregateZero::get(dummyType), DUMMY_OBJECT);
        dummy->setAlignment(llvm::Align(16));
    }

    return llvm::ConstantExpr::getPointerBitCastOrAddrSpaceCast(dummy, type);
}

// the zeroes a read past an array's end reads
llvm::GlobalVariable *zeroSlotOf(llvm::Module &device)
{
    auto zeroSlot = device.getGlobalVariable("__tslang_gpu_zeroes", true);
    if (!zeroSlot)
    {
        auto slotType = llvm::ArrayType::get(llvm::Type::getInt8Ty(device.getContext()), ZERO_SLOT_BYTES);
        zeroSlot = new llvm::GlobalVariable(device, slotType, true, llvm::GlobalValue::InternalLinkage,
                                            llvm::ConstantAggregateZero::get(slotType), "__tslang_gpu_zeroes");
        zeroSlot->setAlignment(llvm::Align(16));
    }

    return zeroSlot;
}

void guardBarrierKernels(llvm::Module &device, const std::set<std::string> &kernelNames)
{
    llvm::SmallVector<llvm::Function *> barrierKernels;
    for (auto &kernelName : kernelNames)
    {
        if (auto kernel = device.getFunction(kernelName); kernel && reachesBarrier(kernel))
        {
            barrierKernels.push_back(kernel);
        }
    }

    if (barrierKernels.empty())
    {
        return;
    }

    auto &context = device.getContext();
    auto i1 = llvm::Type::getInt1Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::get(context, 0);
    auto headerType = llvm::StructType::get(context, {ptr, i64, i64});
    auto isShared = device.getOrInsertFunction(IS_SHARED_STUB, llvm::FunctionType::get(i1, {ptr}, false));

    // the clones, each with `active` last
    std::map<llvm::Function *, llvm::Function *> guarded;
    for (auto function : reachedFrom(barrierKernels))
    {
        // (a print site's call is a record, made by an active thread only: recordPrints)
        if (function->getName().starts_with(".array_grow.") || function->hasFnAttribute(PRINT_ATTR))
        {
            continue;
        }

        llvm::SmallVector<llvm::Type *> params(function->getFunctionType()->params());
        params.push_back(i1);
        auto cloneType = llvm::FunctionType::get(function->getReturnType(), params, function->isVarArg());
        auto clone = llvm::Function::Create(cloneType, function->getLinkage(), function->getName() + ".gpu.guarded",
                                            device);
        llvm::ValueToValueMapTy map;
        for (auto [from, to] : llvm::zip(function->args(), clone->args()))
        {
            to.setName(from.getName());
            map[&from] = &to;
        }

        clone->getArg(clone->arg_size() - 1)->setName("gpu.active");
        llvm::SmallVector<llvm::ReturnInst *> returns;
        llvm::CloneFunctionInto(clone, function, map, llvm::CloneFunctionChangeType::LocalChangesOnly, returns);
        clone->setCallingConv(function->getCallingConv());
        guarded[function] = clone;
    }

    // a clone calls the clones, giving them its `active`
    for (auto [function, clone] : guarded)
    {
        auto active = clone->getArg(clone->arg_size() - 1);
        llvm::SmallVector<llvm::CallInst *> calls;
        for (auto &instruction : llvm::instructions(*clone))
        {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(&instruction))
            {
                if (auto callee = call->getCalledFunction(); callee && guarded.count(callee))
                {
                    calls.push_back(call);
                }
            }
        }

        for (auto call : calls)
        {
            llvm::SmallVector<llvm::Value *> args(call->args());
            args.push_back(active);
            auto replacement =
                llvm::CallInst::Create(guarded[call->getCalledFunction()], args, "", call->getIterator());
            replacement->setCallingConv(call->getCallingConv());
            replacement->setDebugLoc(call->getDebugLoc());
            call->replaceAllUsesWith(replacement);
            call->eraseFromParent();
        }
    }

    // a warp's vote counts the threads that run for an index below n only: a thread past n is in no ballot, is
    // no gpuAny's true, and no gpuAll's false
    for (auto [function, clone] : guarded)
    {
        auto active = clone->getArg(clone->arg_size() - 1);
        for (auto &instruction : llvm::instructions(*clone))
        {
            auto call = llvm::dyn_cast<llvm::CallInst>(&instruction);
            auto callee = call ? call->getCalledFunction() : nullptr;
            if (!callee || call->arg_size() != 1)
            {
                continue;
            }

            auto name = callee->getName();
            llvm::IRBuilder<> builder(call);
            if (name == WARP_BALLOT_STUB || name == WARP_ANY_STUB)
            {
                call->setArgOperand(0, builder.CreateAnd(call->getArgOperand(0), active));
            }
            else if (name == WARP_ALL_STUB)
            {
                call->setArgOperand(0, builder.CreateOr(call->getArgOperand(0), builder.CreateNot(active)));
            }
        }
    }

    // the barrier kernels are their clones now, under their names
    for (auto kernel : barrierKernels)
    {
        auto clone = guarded[kernel];
        auto name = kernel->getName().str();
        kernel->setName(name + ".gpu.unguarded");
        clone->setName(name);
        clone->addFnAttr(ACTIVE_ATTR);
        if (kernel->use_empty())
        {
            kernel->eraseFromParent();
        }
    }

    for (auto [original, function] : guarded)
    {
        auto active = function->getArg(function->arg_size() - 1);
        llvm::SmallVector<llvm::Instruction *> accesses;
        llvm::SmallVector<llvm::CallInst *> grows;
        for (auto &instruction : llvm::instructions(*function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(&instruction))
            {
                if (auto callee = call->getCalledFunction(); callee && (callee->getName().starts_with(".array_grow.") || callee->getName() == "__tslang_gpu_past_end"))
                {
                    grows.push_back(call);
                }
            }
            else if (llvm::isa<llvm::LoadInst, llvm::StoreInst, llvm::AtomicRMWInst, llvm::AtomicCmpXchgInst>(
                         &instruction))
            {
                accesses.push_back(&instruction);
            }
        }

        for (auto grow : grows)
        {
            grow->eraseFromParent();
        }

        for (auto access : accesses)
        {
            auto pointer = llvm::getLoadStorePointerOperand(access);
            if (!pointer)
            {
                pointer = llvm::isa<llvm::AtomicRMWInst>(access)
                              ? llvm::cast<llvm::AtomicRMWInst>(access)->getPointerOperand()
                              : llvm::cast<llvm::AtomicCmpXchgInst>(access)->getPointerOperand();
            }

            auto matched = matchElementAccess(pointer);
            if (!matched)
            {
                continue;
            }

            auto [header, data, element] = *matched;
            auto writes = !llvm::isa<llvm::LoadInst>(access);

            llvm::IRBuilder<> builder(access);
            auto length = builder.CreateLoad(i64, builder.CreateStructGEP(headerType, header, 1), "gpu.length");
            auto index = builder.CreateSExtOrTrunc(*element->idx_begin(), i64);
            // unsigned: a negative index is past the end too
            llvm::Value *runs = builder.CreateICmpULT(index, length, "gpu.in.bounds");
            if (writes)
            {
                runs = builder.CreateAnd(runs, builder.CreateOr(active, builder.CreateCall(isShared, {data})),
                                         "gpu.writes");
            }
            else if (access->getType()->isSingleValueType() &&
                     device.getDataLayout().getTypeStoreSize(access->getType()) <= ZERO_SLOT_BYTES)
            {
                // a read is made always, past the end of the array's first element, and what it gives is then 0: in a
                // branch around it the data's load was made at each read, not once before a loop (#2539;
                // recordKernelFaults does so with zeroes to read). An element of the same array, as a pointer that
                // may be into shared memory or to the zeroes is one the GPU has to look up; only an array of none
                // reads the zeroes, and a gpuShared array's length is a constant
                auto read = llvm::cast<llvm::LoadInst>(access);
                auto first = builder.CreateSelect(builder.CreateIsNotNull(length), data, zeroSlotOf(device), "gpu.first");
                read->setOperand(read->getPointerOperandIndex(),
                                 builder.CreateSelect(runs, pointer, first, "gpu.read.from"));
                llvm::IRBuilder<> after(read->getNextNode());
                auto value = after.CreateSelect(runs, read, skippedRead(device, read->getType()), "gpu.guarded");
                read->replaceUsesWithIf(value, [&](llvm::Use &use) { return use.getUser() != value; });
                continue;
            }

            auto thenTerminator = llvm::SplitBlockAndInsertIfThen(runs, access->getIterator(), false);
            auto tail = access->getParent();
            access->moveBefore(thenTerminator->getIterator());
            if (!access->getType()->isVoidTy())
            {
                // what a skipped read (or Atomics) gives: 0
                auto phi = llvm::PHINode::Create(access->getType(), 2, "gpu.guarded", tail->begin());
                access->replaceAllUsesWith(phi);
                phi->addIncoming(access, thenTerminator->getParent());
                phi->addIncoming(skippedRead(device, access->getType()), builder.GetInsertBlock());
            }
        }
    }
}

// an index as it was before it was widened or narrowed for a comparison or an address
llvm::Value *stripIndexCasts(llvm::Value *value)
{
    while (llvm::isa<llvm::SExtInst, llvm::ZExtInst, llvm::TruncInst>(value))
    {
        value = llvm::cast<llvm::Instruction>(value)->getOperand(0);
    }

    return value;
}

// A write past an array's end grows the array on the CPU; a GPU cannot (its memory is not the heap). In the
// kernels that do not wait at a barrier (whose guard drops such writes: guardBarrierKernels), and what they call,
// each write of an array's element (a store, an Atomics; a field of a tuple element too) is made only inside the
// array: past its end it is not made, and the first such write is recorded in FAULT_GLOBAL, which the runtime
// reads after the kernel and stops the program with (GpuRuntime.c's gpuFaultReport). A read of an element is
// guarded the same way: past the end it gives 0 and is recorded (FAULT_READ; the CPU does not check one). The compiler's own check
// before such a write (the CPU's grow, or in a @kernel __tslang_gpu_past_end) goes when the write it is for is
// guarded here; one whose write is not recognized stays a trap, so that no write past the end is made unseen.
void recordKernelFaults(llvm::Module &device, const std::set<std::string> &kernelNames)
{
    llvm::SmallVector<llvm::Function *> kernels;
    for (auto &kernelName : kernelNames)
    {
        if (auto kernel = device.getFunction(kernelName); kernel && !kernel->hasFnAttribute(ACTIVE_ATTR))
        {
            kernels.push_back(kernel);
        }
    }

    if (kernels.empty())
    {
        return;
    }

    auto &context = device.getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::get(context, 0);
    auto headerType = llvm::StructType::get(context, {ptr, i64, i64});
    auto faultType = llvm::StructType::get(context, {i32, i32, i64, i64});
    auto fault = device.getGlobalVariable(FAULT_GLOBAL);
    if (!fault)
    {
        fault = new llvm::GlobalVariable(device, faultType, false, llvm::GlobalValue::ExternalLinkage,
                                         llvm::ConstantAggregateZero::get(faultType), FAULT_GLOBAL);
        fault->setAlignment(llvm::Align(8));
    }

    // the record: the first fault's thread, index and length (the flag taken by one thread only)
    auto record = device.getFunction(FAULT_RECORD_FUNCTION);
    if (!record)
    {
        record = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getVoidTy(context), {i64, i64, i32}, false),
                                        llvm::GlobalValue::InternalLinkage, FAULT_RECORD_FUNCTION, device);
        record->addFnAttr(llvm::Attribute::Cold);
        record->addFnAttr(llvm::Attribute::NoInline);
        auto entry = llvm::BasicBlock::Create(context, "entry", record);
        auto write = llvm::BasicBlock::Create(context, "write", record);
        auto done = llvm::BasicBlock::Create(context, "done", record);
        llvm::IRBuilder<> builder(entry);
        auto exchange = builder.CreateAtomicCmpXchg(builder.CreateStructGEP(faultType, fault, 0), builder.getInt32(0),
                                                    record->getArg(2), llvm::MaybeAlign(4),
                                                    llvm::AtomicOrdering::Monotonic, llvm::AtomicOrdering::Monotonic);
        builder.CreateCondBr(builder.CreateExtractValue(exchange, 1), write, done);
        builder.SetInsertPoint(write);
        auto thread = builder.CreateCall(device.getOrInsertFunction(FAULT_THREAD_STUB, llvm::FunctionType::get(i32, false)));
        builder.CreateStore(thread, builder.CreateStructGEP(faultType, fault, 1));
        builder.CreateStore(record->getArg(0), builder.CreateStructGEP(faultType, fault, 2));
        builder.CreateStore(record->getArg(1), builder.CreateStructGEP(faultType, fault, 3));
        builder.CreateBr(done);
        builder.SetInsertPoint(done);
        builder.CreateRetVoid();
    }

    // a call deeper than the copies of a function that calls itself (unrollKernelRecursion)
    if (auto tooDeep = device.getFunction(RECURSION_STUB))
    {
        for (auto user : llvm::make_early_inc_range(tooDeep->users()))
        {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(user))
            {
                llvm::IRBuilder<> builder(call);
                builder.CreateCall(record, {builder.getInt64(RECURSION_DEPTH), builder.getInt64(0),
                                            builder.getInt32(FAULT_DEEP)});
                call->eraseFromParent();
            }
        }
    }

    // a call with the stack of a function made a loop full (stackKernelRecursion), given the stack's depth
    if (auto stackFull = device.getFunction(STACK_STUB))
    {
        for (auto user : llvm::make_early_inc_range(stackFull->users()))
        {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(user))
            {
                llvm::IRBuilder<> builder(call);
                builder.CreateCall(record, {call->getArgOperand(0), builder.getInt64(0), builder.getInt32(FAULT_STACK)});
                call->eraseFromParent();
            }
        }
    }

    // the record writes FAULT_GLOBAL only, never an array's header: said as an alias scope of its own, so that a
    // header's data and length are still read once before a loop, not at each access (to LLVM the record's call in
    // the loop could write anything)
    llvm::MDBuilder metadata(context);
    auto faultScope = metadata.createAnonymousAliasScope(metadata.createAnonymousAliasScopeDomain("tslang.gpu.fault"));
    auto faultScopes = llvm::MDNode::get(context, {faultScope});
    auto notFault = [&](llvm::Instruction *access) {
        access->setMetadata(llvm::LLVMContext::MD_noalias,
                            llvm::MDNode::concatenate(access->getMetadata(llvm::LLVMContext::MD_noalias), faultScopes));
    };

    for (auto function : reachedFrom(kernels))
    {
        if (function == record || function->getName().starts_with(".array_grow."))
        {
            continue;
        }

        llvm::SmallVector<llvm::Instruction *> writes;
        llvm::SmallVector<llvm::LoadInst *> reads;
        llvm::SmallVector<llvm::CallInst *> checks;
        for (auto &instruction : llvm::instructions(*function))
        {
            if (llvm::isa<llvm::StoreInst, llvm::AtomicRMWInst, llvm::AtomicCmpXchgInst>(&instruction))
            {
                writes.push_back(&instruction);
            }
            else if (auto load = llvm::dyn_cast<llvm::LoadInst>(&instruction))
            {
                reads.push_back(load);
            }
            else if (auto call = llvm::dyn_cast<llvm::CallInst>(&instruction))
            {
                if (auto callee = call->getCalledFunction();
                    callee && (callee->getName().starts_with(".array_grow.") || callee->getName() == "__tslang_gpu_past_end"))
                {
                    checks.push_back(call);
                }
            }
        }

        // the indices whose writes are guarded
        llvm::SmallPtrSet<llvm::Value *, 8> guarded;
        llvm::SmallVector<llvm::Instruction *> accesses(writes.begin(), writes.end());
        accesses.append(reads.begin(), reads.end());
        for (auto access : accesses)
        {
            auto isRead = llvm::isa<llvm::LoadInst>(access);
            auto pointer = llvm::getLoadStorePointerOperand(access);
            if (!pointer)
            {
                pointer = llvm::isa<llvm::AtomicRMWInst>(access)
                              ? llvm::cast<llvm::AtomicRMWInst>(access)->getPointerOperand()
                              : llvm::cast<llvm::AtomicCmpXchgInst>(access)->getPointerOperand();
            }

            auto matched = matchElementAccess(pointer);
            if (!matched)
            {
                continue;
            }

            auto [header, data, element] = *matched;
            llvm::IRBuilder<> builder(access);
            auto length = builder.CreateLoad(i64, builder.CreateStructGEP(headerType, header, 1), "gpu.length");
            notFault(length);
            if (data)
            {
                notFault(data);
            }
            auto index = builder.CreateSExtOrTrunc(*element->idx_begin(), i64);
            // unsigned: a negative index is past the end too
            auto inside = builder.CreateICmpULT(index, length, "gpu.inside");
            if (isRead && device.getDataLayout().getTypeStoreSize(access->getType()) <= ZERO_SLOT_BYTES)
            {
                // a read is made always, of the element or past the end of zeroes, and only the record is
                // branched to: the data's load, used on the way the loop always goes, is then made once before
                // the loop (in a branch around the read it was made at each one: a matrix * vector kernel ran 1.6
                // times as long on NVIDIA, 2.1 times on Intel)
                auto read = llvm::cast<llvm::LoadInst>(access);
                read->setOperand(read->getPointerOperandIndex(),
                                 builder.CreateSelect(inside, pointer, zeroSlotOf(device), "gpu.read.from"));
                auto after = read->getIterator();
                if (read->getType()->isPointerTy())
                {
                    // an object's pointer: past the end, the dummy object rather than the zeroes' null
                    llvm::IRBuilder<> objectBuilder(read->getNextNode());
                    auto object = objectBuilder.CreateSelect(inside, read, skippedRead(device, read->getType()),
                                                             "gpu.read.object");
                    read->replaceUsesWithIf(object, [&](llvm::Use &use) { return use.getUser() != object; });
                    after = llvm::cast<llvm::Instruction>(object)->getIterator();
                }
                auto recordTerminator =
                    llvm::SplitBlockAndInsertIfThen(builder.CreateNot(inside), std::next(after), false);
                llvm::IRBuilder<> faultBuilder(recordTerminator);
                faultBuilder.CreateCall(record, {index, length, faultBuilder.getInt32(FAULT_READ)})
                    ->setMetadata(llvm::LLVMContext::MD_alias_scope, faultScopes);
                continue;
            }

            llvm::Instruction *thenTerminator = nullptr;
            llvm::Instruction *elseTerminator = nullptr;
            llvm::SplitBlockAndInsertIfThenElse(inside, access->getIterator(), &thenTerminator, &elseTerminator);
            auto tail = access->getParent();
            access->moveBefore(thenTerminator->getIterator());
            llvm::IRBuilder<> faultBuilder(elseTerminator);
            auto recorded =
                faultBuilder.CreateCall(record, {index, length, builder.getInt32(isRead ? FAULT_READ : FAULT_WRITE)});
            recorded->setMetadata(llvm::LLVMContext::MD_alias_scope, faultScopes);
            if (!access->getType()->isVoidTy())
            {
                // what the skipped read or Atomics gives: 0
                auto phi = llvm::PHINode::Create(access->getType(), 2, isRead ? "gpu.read" : "gpu.written",
                                                 tail->begin());
                access->replaceAllUsesWith(phi);
                phi->addIncoming(access, thenTerminator->getParent());
                phi->addIncoming(isRead ? skippedRead(device, access->getType())
                                        : llvm::Constant::getNullValue(access->getType()),
                                 elseTerminator->getParent());
            }

            if (!isRead)
            {
                guarded.insert(stripIndexCasts(*element->idx_begin()));
            }
        }

        // the compiler's check before a write: `br (index >= length), check, write`
        for (auto call : checks)
        {
            auto covered = false;
            if (auto before = call->getParent()->getSinglePredecessor())
            {
                if (auto branch = llvm::dyn_cast<llvm::CondBrInst>(before->getTerminator()))
                {
                    if (auto compare = llvm::dyn_cast<llvm::ICmpInst>(branch->getCondition()))
                    {
                        covered = guarded.count(stripIndexCasts(compare->getOperand(0))) > 0;
                    }
                }
            }

            if (!covered)
            {
                llvm::IRBuilder<> builder(call);
                builder.CreateIntrinsic(llvm::Intrinsic::trap, {});
            }

            call->eraseFromParent();
        }
    }
}

// the device module, whatever the GPU: the kernels and what they reach, or an error for what cannot run on one
// a module's print sites, `.gpu.print.<n>` (the host's and the device's alike), each with the number a record says
// it by: n + 1 (a record of 0 is none: GpuRuntime.c stops there)
std::vector<std::pair<llvm::Function *, uint64_t>> printSites(llvm::Module &module)
{
    std::vector<std::pair<llvm::Function *, uint64_t>> sites;
    for (auto &function : module)
    {
        uint64_t number = 0;
        auto name = function.getName();
        if (function.hasFnAttribute(PRINT_ATTR) && name.consume_front(".gpu.print.") &&
            !name.getAsInteger(10, number))
        {
            sites.push_back({&function, number + 1});
        }
    }

    return sites;
}

// print in a kernel: each call of a print site becomes a record in PRINT_GLOBAL, { site + 1, its arguments }, a
// word each (an argument's bytes at the start of its word), at a place the thread takes with an atomic add. A
// record that does not fit is counted as dropped, and the one that runs past the end ends the records with a 0.
// A thread of a barrier kernel past n (guardBarrierKernels' `active` false) prints nothing.
void recordPrints(llvm::Module &device)
{
    auto sites = printSites(device);
    if (sites.empty())
    {
        return;
    }

    auto &context = device.getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto bufferType = llvm::StructType::get(context, {i32, i32, llvm::ArrayType::get(i64, PRINT_WORDS)});
    auto buffer = new llvm::GlobalVariable(device, bufferType, false, llvm::GlobalValue::ExternalLinkage,
                                           llvm::ConstantAggregateZero::get(bufferType), PRINT_GLOBAL);
    buffer->setAlignment(llvm::Align(8));

    for (auto [site, number] : sites)
    {
        for (auto user : llvm::make_early_inc_range(site->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallInst>(user);
            if (!call || call->getCalledFunction() != site)
            {
                continue;
            }

            auto caller = call->getFunction();
            llvm::IRBuilder<> builder(call);
            llvm::Instruction *at = call;
            if (caller->getName().ends_with(".gpu.guarded") || caller->hasFnAttribute(ACTIVE_ATTR))
            {
                at = llvm::SplitBlockAndInsertIfThen(caller->getArg(caller->arg_size() - 1), call->getIterator(),
                                                     false);
                builder.SetInsertPoint(at);
            }

            auto words = (uint32_t)(1 + call->arg_size());
            auto start = builder.CreateAtomicRMW(llvm::AtomicRMWInst::Add, builder.CreateStructGEP(bufferType, buffer, 0),
                                                 builder.getInt32(words), llvm::MaybeAlign(4),
                                                 llvm::AtomicOrdering::Monotonic);
            auto end = builder.CreateAdd(start, builder.getInt32(words));
            auto fits = builder.CreateICmpULE(end, builder.getInt32(PRINT_WORDS));
            llvm::Instruction *fitsTerminator = nullptr;
            llvm::Instruction *dropTerminator = nullptr;
            llvm::SplitBlockAndInsertIfThenElse(fits, at->getIterator(), &fitsTerminator, &dropTerminator);

            auto word = [&](llvm::IRBuilder<> &b, llvm::Value *offset) {
                return b.CreateInBoundsGEP(bufferType, buffer,
                                           {b.getInt32(0), b.getInt32(2), b.CreateZExt(offset, i64)});
            };

            llvm::IRBuilder<> fitsBuilder(fitsTerminator);
            fitsBuilder.CreateStore(llvm::ConstantInt::get(i64, number), word(fitsBuilder, start));
            for (unsigned arg = 0; arg < call->arg_size(); arg++)
            {
                fitsBuilder.CreateStore(call->getArgOperand(arg),
                                        word(fitsBuilder, fitsBuilder.CreateAdd(start, fitsBuilder.getInt32(1 + arg))));
            }

            llvm::IRBuilder<> dropBuilder(dropTerminator);
            dropBuilder.CreateAtomicRMW(llvm::AtomicRMWInst::Add, dropBuilder.CreateStructGEP(bufferType, buffer, 1),
                                        dropBuilder.getInt32(1), llvm::MaybeAlign(4), llvm::AtomicOrdering::Monotonic);
            // the record that runs past the end: a 0 where it starts ends the records
            auto straddles = dropBuilder.CreateICmpULT(start, dropBuilder.getInt32(PRINT_WORDS));
            auto endTerminator = llvm::SplitBlockAndInsertIfThen(straddles, dropTerminator->getIterator(), false);
            llvm::IRBuilder<> endBuilder(endTerminator);
            endBuilder.CreateStore(llvm::ConstantInt::get(i64, 0), word(endBuilder, start));

            call->eraseFromParent();
        }
    }
}

// The host's side of print in a kernel: PRINT_REPLAY(site, words) calls the site's function with the arguments its
// record has, and gives the words they took (-1 for a site that is none)
llvm::Function *makePrintReplay(llvm::Module &module)
{
    auto sites = printSites(module);
    if (sites.empty())
    {
        return nullptr;
    }

    auto &context = module.getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::getUnqual(context);
    auto replay = llvm::Function::Create(llvm::FunctionType::get(i32, {i64, ptr}, false),
                                         llvm::GlobalValue::InternalLinkage, PRINT_REPLAY, module);
    auto entry = llvm::BasicBlock::Create(context, "entry", replay);
    auto none = llvm::BasicBlock::Create(context, "none", replay);
    llvm::IRBuilder<> builder(entry);
    auto choose = builder.CreateSwitch(replay->getArg(0), none, sites.size());
    builder.SetInsertPoint(none);
    builder.CreateRet(builder.getInt32(-1));
    for (auto [site, number] : sites)
    {
        auto block = llvm::BasicBlock::Create(context, "site", replay);
        choose->addCase(llvm::ConstantInt::get(i64, number), block);
        llvm::IRBuilder<> siteBuilder(block);
        llvm::SmallVector<llvm::Value *> args;
        for (auto [arg, type] : llvm::enumerate(site->getFunctionType()->params()))
        {
            args.push_back(siteBuilder.CreateLoad(
                type, siteBuilder.CreateConstInBoundsGEP1_32(i64, replay->getArg(1), (unsigned)arg)));
        }

        siteBuilder.CreateCall(site, args);
        siteBuilder.CreateRet(siteBuilder.getInt32((int32_t)args.size()));
    }

    return replay;
}

// a value as it was put into an aggregate: the method MLIRGen takes from a vtable goes through a { fn, this, ... }
// before it is called
static llvm::Value *throughAggregates(llvm::Value *value)
{
    while (auto extract = llvm::dyn_cast<llvm::ExtractValueInst>(value))
    {
        auto inserted = llvm::FindInsertedValue(extract->getAggregateOperand(), extract->getIndices());
        if (!inserted)
        {
            break;
        }

        value = inserted;
    }

    return value->stripPointerCasts();
}

// a class's name in LLVM's (an identified struct, "Shape" or, made again, "Shape.1")
static std::string classNameOf(llvm::Type *type)
{
    auto structType = llvm::dyn_cast<llvm::StructType>(type);
    if (!structType || !structType->hasName())
    {
        return "";
    }

    auto name = structType->getName();
    auto dot = name.rfind('.');
    if (dot != llvm::StringRef::npos && dot + 1 < name.size() &&
        llvm::all_of(name.substr(dot + 1), [](char c) { return llvm::isDigit(c); }))
    {
        name = name.substr(0, dot);
    }

    return name.str();
}

// A method a subclass overrides, called in a kernel: MLIRGen calls it through the object's vtable, which is the
// CPU's (its address the CPU's, its methods the CPU's code). Each such call becomes a call of each method the object
// may have there (its class's and its subclasses'), chosen by the object's vtable: VTABLES_GLOBAL holds the CPU's
// addresses of the vtables, which the runtime writes into the module. An object no class of them has (the zeroed one
// of a read past the end) calls none, and the call's value is 0.
//
// VTABLES_HOST, the host's, is each class's { vtable, bytes of its objects }, those of VTABLES_GLOBAL first, given to
// the runtime before a launch of class objects (__tslang_gpu_vtables_to): an object is copied to the GPU as its own
// class has it (a Square in a Shape[] has its side, which its own methods read).
//
// A class's fields that are arrays (`verts: number[]`, MLIRGenImpl's gpuObjectSize: `arrayFields`, by the class's
// LLVM name, each field's offset and its element's size) are among its pointer fields: their entries in
// `.gpu.pointers` have the element's size in their top 16 bits (an object's has 0), and the runtime copies such an
// array to the GPU with its object.
using GpuArrayFields = std::map<std::string, std::map<uint32_t, uint32_t>>;

void devirtualizeCalls(llvm::Module &device, llvm::Module &host, const std::set<std::string> &kernelNames,
                       const GpuArrayFields &arrayFields)
{
    auto &layout = device.getDataLayout();
    struct Site
    {
        llvm::CallInst *call;
        llvm::Value *vtable;
        // the methods, each with the vtables that have it
        llvm::SmallVector<std::pair<llvm::Function *, llvm::SmallVector<llvm::GlobalVariable *>>> methods;
    };

    // the classes the kernels make objects of: the vtables their code writes (into the objects)
    std::set<llvm::GlobalVariable *> madeVtables;
    {
        llvm::SmallVector<llvm::Function *> kernels;
        for (auto &kernelName : kernelNames)
        {
            if (auto kernel = device.getFunction(kernelName))
            {
                kernels.push_back(kernel);
            }
        }

        auto reached = reachedFrom(kernels);
        for (auto &global : device.globals())
        {
            if (!global.getName().ends_with("..vtbl"))
            {
                continue;
            }

            llvm::SmallVector<llvm::User *> users(global.users());
            while (!users.empty())
            {
                auto user = users.pop_back_val();
                if (auto instruction = llvm::dyn_cast<llvm::Instruction>(user))
                {
                    if (reached.count(instruction->getFunction()))
                    {
                        madeVtables.insert(&global);
                        break;
                    }
                }
                else if (llvm::isa<llvm::ConstantExpr>(user))
                {
                    users.append(user->user_begin(), user->user_end());
                }
            }
        }
    }

    // a call through the object's vtable, and the methods it may call
    auto siteOf = [&](llvm::CallInst *call) -> std::optional<Site> {
        // fn = load (vtable + slot), vtable = load (the object's first field)
        auto method = llvm::dyn_cast<llvm::LoadInst>(throughAggregates(call->getCalledOperand()));
        if (!method)
        {
            return std::nullopt;
        }

        llvm::APInt offset(layout.getIndexTypeSizeInBits(method->getPointerOperandType()), 0);
        auto vtable = llvm::dyn_cast<llvm::LoadInst>(
            method->getPointerOperand()->stripAndAccumulateConstantOffsets(layout, offset, true));
        if (!vtable)
        {
            return std::nullopt;
        }

        // the object's class: the struct nearest the object, of those its first field is taken through
        llvm::GlobalValue *rtti = nullptr;
        for (auto pointer = vtable->getPointerOperand(); auto gep = llvm::dyn_cast<llvm::GEPOperator>(pointer);
             pointer = gep->getPointerOperand())
        {
            auto name = classNameOf(gep->getSourceElementType());
            if (auto classRtti = name.empty() ? nullptr : device.getNamedValue(name + "..rtti"))
            {
                rtti = classRtti;
            }
        }

        // the vtables of the class and its subclasses: those that have its rtti. An object whose class is not in
        // sight (its vtable read from the pointer, as `instanceof` does of what a function made): its `.instanceOf`,
        // which every class's vtable has in its place, of the classes the kernels make
        Site site{call, vtable, {}};
        for (auto &global : device.globals())
        {
            auto initializer =
                global.hasInitializer() ? llvm::dyn_cast<llvm::ConstantStruct>(global.getInitializer()) : nullptr;
            if (!initializer || !global.getName().ends_with("..vtbl") ||
                (rtti ? !llvm::is_contained(initializer->operands(), rtti) : !madeVtables.count(&global)))
            {
                continue;
            }

            auto structLayout = layout.getStructLayout(initializer->getType());
            if (offset.getZExtValue() >= structLayout->getSizeInBytes())
            {
                continue;
            }

            auto index = structLayout->getElementContainingOffset(offset.getZExtValue());
            auto callee = llvm::dyn_cast<llvm::Function>(initializer->getOperand(index)->stripPointerCasts());
            if (structLayout->getElementOffset(index) != offset.getZExtValue() || !callee ||
                callee->getFunctionType() != call->getFunctionType() ||
                (!rtti && !callee->getName().ends_with("..instanceOf")))
            {
                continue;
            }

            auto found = llvm::find_if(site.methods, [&](auto &entry) { return entry.first == callee; });
            if (found == site.methods.end())
            {
                site.methods.push_back({callee, {&global}});
            }
            else
            {
                found->second.push_back(&global);
            }
        }

        if (site.methods.empty())
        {
            return std::nullopt;
        }

        return site;
    };

    // the calls the kernels reach, and through them the methods they may call
    std::vector<Site> sites;
    std::set<llvm::Function *> seen;
    std::vector<llvm::Function *> work;
    for (auto &kernelName : kernelNames)
    {
        if (auto kernel = device.getFunction(kernelName))
        {
            work.push_back(kernel);
        }
    }

    while (!work.empty())
    {
        auto function = work.back();
        work.pop_back();
        if (function->isDeclaration() || !seen.insert(function).second)
        {
            continue;
        }

        for (auto &instruction : llvm::instructions(*function))
        {
            auto call = llvm::dyn_cast<llvm::CallInst>(&instruction);
            if (!call)
            {
                continue;
            }

            if (auto callee = call->getCalledFunction())
            {
                work.push_back(callee);
            }
            else if (auto site = siteOf(call))
            {
                for (auto &[method, methodVtables] : site->methods)
                {
                    work.push_back(method);
                }

                sites.push_back(std::move(*site));
            }
        }
    }

    // the vtables' places in the table, as the host's table has them first
    std::vector<llvm::GlobalVariable *> vtables;
    for (auto &site : sites)
    {
        for (auto &[method, methodVtables] : site.methods)
        {
            for (auto vtable : methodVtables)
            {
                if (!llvm::is_contained(vtables, vtable))
                {
                    vtables.push_back(vtable);
                }
            }
        }
    }

    auto &context = device.getContext();
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::get(context, 0);

    // the host's: these, then every other class's, each { vtable, bytes, its pointer fields' offsets, how many }
    // (a field of another object, which the runtime follows: the vtable's pointer, at 0, is not one)
    llvm::SmallVector<llvm::Constant *> hostEntries;
    std::set<std::string> listed;
    auto entryType = llvm::StructType::get(context, {ptr, i64, ptr, i64});
    std::function<void(llvm::Type *, uint64_t, llvm::SmallVectorImpl<uint32_t> &)> pointerOffsets =
        [&](llvm::Type *type, uint64_t at, llvm::SmallVectorImpl<uint32_t> &offsets) {
            if (type->isPointerTy())
            {
                if (at)
                {
                    offsets.push_back((uint32_t)at);
                }
            }
            else if (auto structType = llvm::dyn_cast<llvm::StructType>(type))
            {
                auto structLayout = host.getDataLayout().getStructLayout(structType);
                for (unsigned i = 0; i < structType->getNumElements(); i++)
                {
                    pointerOffsets(structType->getElementType(i), at + structLayout->getElementOffset(i), offsets);
                }
            }
            else if (auto arrayType = llvm::dyn_cast<llvm::ArrayType>(type))
            {
                auto elementBytes = host.getDataLayout().getTypeAllocSize(arrayType->getElementType());
                for (uint64_t i = 0; i < arrayType->getNumElements(); i++)
                {
                    pointerOffsets(arrayType->getElementType(), at + i * elementBytes, offsets);
                }
            }
        };
    auto addEntry = [&](llvm::StringRef vtableName) {
        auto hostVtable = host.getNamedGlobal(vtableName);
        auto storage = llvm::StructType::getTypeByName(context, vtableName.drop_back(strlen("..vtbl")));
        if (!hostVtable || !storage || !storage->isSized() || !listed.insert(vtableName.str()).second)
        {
            return false;
        }

        llvm::SmallVector<uint32_t> offsets;
        pointerOffsets(storage, 0, offsets);
        // (a field past 64 KB is not followed: no class a kernel takes is that big)
        llvm::erase_if(offsets, [](uint32_t offset) { return offset > 0xffff; });
        auto arrays = arrayFields.find(storage->getName().str());
        if (arrays != arrayFields.end())
        {
            for (auto [offset, elementSize] : arrays->second)
            {
                auto field = llvm::find(offsets, offset);
                // (0xffff: an array of class objects)
                if (field == offsets.end() || elementSize == 0 || elementSize > 0xffff)
                {
                    llvm::report_fatal_error(llvm::Twine("tslang gpu: the array field at ") + llvm::Twine(offset) +
                                             " of '" + storage->getName() + "' is not one of its pointers");
                }

                *field |= elementSize << 16;
            }
        }
        llvm::Constant *offsetsGlobal = llvm::ConstantPointerNull::get(ptr);
        if (!offsets.empty())
        {
            auto offsetsConstant = llvm::ConstantDataArray::get(context, llvm::ArrayRef<uint32_t>(offsets));
            offsetsGlobal = new llvm::GlobalVariable(host, offsetsConstant->getType(), true,
                                                     llvm::GlobalValue::PrivateLinkage, offsetsConstant,
                                                     ".gpu.pointers");
        }

        hostEntries.push_back(llvm::ConstantStruct::get(
            entryType, {hostVtable, llvm::ConstantInt::get(i64, host.getDataLayout().getTypeAllocSize(storage)),
                        offsetsGlobal, llvm::ConstantInt::get(i64, offsets.size())}));
        return true;
    };

    for (auto vtable : vtables)
    {
        if (!addEntry(vtable->getName()))
        {
            // a vtable of the GPU's the CPU's table has not: its place is kept, and matches no object
            hostEntries.push_back(llvm::ConstantStruct::get(
                entryType, {llvm::ConstantPointerNull::get(ptr), llvm::ConstantInt::get(i64, 0),
                            llvm::ConstantPointerNull::get(ptr), llvm::ConstantInt::get(i64, 0)}));
        }
    }

    for (auto &global : host.globals())
    {
        if (global.getName().ends_with("..vtbl"))
        {
            addEntry(global.getName());
        }
    }

    if (!hostEntries.empty())
    {
        auto hostTableType = llvm::ArrayType::get(entryType, hostEntries.size());
        new llvm::GlobalVariable(host, hostTableType, true, llvm::GlobalValue::PrivateLinkage,
                                 llvm::ConstantArray::get(hostTableType, hostEntries), VTABLES_HOST);
    }

    llvm::GlobalVariable *table = nullptr;
    llvm::ArrayType *tableType = nullptr;
    if (!sites.empty())
    {
        tableType = llvm::ArrayType::get(i64, vtables.size());
        table = new llvm::GlobalVariable(device, tableType, false, llvm::GlobalValue::ExternalLinkage,
                                         llvm::ConstantAggregateZero::get(tableType), VTABLES_GLOBAL);
        table->setAlignment(llvm::Align(8));
    }

    // an object a kernel makes (lowerKernelObjects) gets its class's vtable as the CPU has it, the address the
    // calls above compare with (the GPU's own copy of the vtable would match none); a class no call above chooses
    // by gets none (nothing on the GPU reads it)
    for (auto function : seen)
    {
        for (auto &instruction : llvm::make_early_inc_range(llvm::instructions(*function)))
        {
            auto store = llvm::dyn_cast<llvm::StoreInst>(&instruction);
            auto vtable = store ? llvm::dyn_cast<llvm::GlobalVariable>(store->getValueOperand()->stripPointerCasts())
                                : nullptr;
            if (!vtable || !vtable->getName().ends_with("..vtbl"))
            {
                continue;
            }

            auto found = llvm::find(vtables, vtable);
            llvm::Value *hostVtable = llvm::ConstantPointerNull::get(llvm::cast<llvm::PointerType>(vtable->getType()));
            if (table && found != vtables.end())
            {
                llvm::IRBuilder<> builder(store);
                auto slot = builder.CreateConstInBoundsGEP2_64(tableType, table, 0, found - vtables.begin());
                hostVtable = builder.CreateIntToPtr(builder.CreateAlignedLoad(i64, slot, llvm::Align(8)),
                                                    store->getValueOperand()->getType());
            }

            store->setOperand(0, hostVtable);
        }
    }

    if (sites.empty())
    {
        return;
    }

    for (auto &site : sites)
    {
        auto call = site.call;
        auto before = call->getParent();
        auto after = before->splitBasicBlock(call, "virtual.done");
        before->getTerminator()->eraseFromParent();

        llvm::IRBuilder<> builder(before);
        auto key = builder.CreatePtrToInt(site.vtable, i64);
        llvm::SmallVector<llvm::Value *> args(call->args());
        llvm::SmallVector<std::pair<llvm::Value *, llvm::BasicBlock *>> results;
        for (auto &[method, methodVtables] : site.methods)
        {
            llvm::Value *matches = builder.getFalse();
            for (auto vtable : methodVtables)
            {
                auto place = builder.CreateConstInBoundsGEP2_32(
                    tableType, table, 0, (unsigned)(llvm::find(vtables, vtable) - vtables.begin()));
                matches = builder.CreateOr(matches, builder.CreateICmpEQ(key, builder.CreateLoad(i64, place)));
            }

            auto callBlock = llvm::BasicBlock::Create(context, "virtual." + method->getName(), before->getParent(),
                                                      after);
            auto next = llvm::BasicBlock::Create(context, "virtual.next", before->getParent(), after);
            builder.CreateCondBr(matches, callBlock, next);

            llvm::IRBuilder<> callBuilder(callBlock);
            auto direct = callBuilder.CreateCall(method, args);
            direct->setCallingConv(method->getCallingConv());
            callBuilder.CreateBr(after);
            results.push_back({direct, callBlock});
            builder.SetInsertPoint(next);
        }

        // no class of them: 0
        builder.CreateBr(after);
        if (!call->getType()->isVoidTy())
        {
            llvm::IRBuilder<> afterBuilder(&after->front());
            auto phi = afterBuilder.CreatePHI(call->getType(), results.size() + 1);
            for (auto [value, block] : results)
            {
                phi->addIncoming(value, block);
            }

            phi->addIncoming(llvm::Constant::getNullValue(call->getType()), builder.GetInsertBlock());
            call->replaceAllUsesWith(phi);
        }

        call->eraseFromParent();
    }
}

// the module's llvm.lifetime.start/end calls, gone
static void eraseLifetimeMarkers(llvm::Module &module)
{
    for (auto &function : module)
    {
        for (auto &instruction : llvm::make_early_inc_range(llvm::instructions(function)))
        {
            if (auto intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&instruction);
                intrinsic && intrinsic->isLifetimeStartOrEnd())
            {
                intrinsic->eraseFromParent();
            }
        }
    }
}

// a function's name as the program wrote it: no type arguments, no compiler prefix
static std::string sourceName(llvm::StringRef name)
{
    auto text = name.str();
    if (auto angle = text.find('<'); angle != std::string::npos)
    {
        text.resize(angle);
    }

    while (!text.empty() && (text.front() == '.' || text.front() == '_'))
    {
        text.erase(text.begin());
    }

    if (auto underscore = text.find_last_of('_');
        underscore != std::string::npos && underscore + 1 < text.size() &&
        text.find_first_not_of("0123456789", underscore + 1) == std::string::npos)
    {
        text.resize(underscore); // a compiler-made name's number (`any_keys_1774...`)
    }

    return text;
}

// -mm=rc's heap: the C runtime's malloc and calloc, which on Windows ProcessHeapPass makes the process heap's
// (Linux keeps the C names)
static bool isHeapMake(llvm::StringRef name)
{
    return name == "__tslang_heap_malloc" || name == "__tslang_heap_calloc" || name == "malloc" || name == "calloc";
}

// a function the compiler made, not one the program has: `.any_keys_...`, an exception's `eh.` copy, a C++ name
static bool isCompilerMade(llvm::StringRef name)
{
    return (name.starts_with(".") && !name.starts_with(".gpu_arrow_")) || name.starts_with("eh.") ||
           name.contains("@@") || name.contains("<!ts.");
}

// why a call the GPU does not have is there, from the names on the way to it: a check that throws (an index of `any`,
// a length out of range), a key looked up at run time, something made on the CPU's heap
static std::string unsupportedReason(llvm::ArrayRef<llvm::Function *> path, llvm::Function &callee)
{
    // in the callee's name or a compiler-made function's on the way (not the program's own: a kernel named
    // `computeError` throws nothing)
    auto has = [&](llvm::StringRef part) {
        if (callee.getName().contains(part))
        {
            return true;
        }

        for (auto function : path)
        {
            if (isCompilerMade(function->getName()) && function->getName().contains(part))
            {
                return true;
            }
        }

        return false;
    };

    // an exception's class brings its table of keys along, so these come first
    if (has("RangeError"))
    {
        return "it can throw a RangeError (an array's length checked when it runs, `new Array<number>(n)`), and the GPU "
               "throws nothing: make an array of a constant length (`new Array<number>(16)`)";
    }

    if (has("TypeError"))
    {
        return "it can throw a TypeError (a value whose type is checked when it runs, one of `any` say), and the GPU "
               "throws nothing: give the kernel's code typed values";
    }

    if (has("Error") || has("throw") || has("Throw"))
    {
        return "it can throw an exception, and the GPU throws nothing";
    }

    if (has("any_keys") || has("dictionary") || has("Dictionary"))
    {
        return "it looks up a key when it runs (a field of `any` or of a dictionary): give the kernel's code typed "
               "values";
    }

    // (-mm=rc's string, made in the function that calls the callee, its copy first: the heap's malloc there)
    auto allocatesThere = false;
    if (!path.empty())
    {
        for (auto &instruction : llvm::instructions(*path.back()))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction); call && call->getCalledFunction())
            {
                auto name = call->getCalledFunction()->getName();
                allocatesThere |= isHeapMake(name);
            }
        }
    }

    if (has("GC_malloc") || has("malloc") || has("ts_alloc") || has("concat") || has("String") || allocatesThere)
    {
        return "it makes something on the CPU's heap (a string, an array of a length known only when it runs): a "
               "kernel makes arrays of a constant length and objects it keeps to itself";
    }

    return "";
}

// the error for a call the GPU does not have: which kernel reaches it, the way there, and why it is likely there
static std::string describeUnsupportedCall(llvm::Module &device, llvm::Function &callee,
                                           const std::set<std::string> &kernelNames)
{
    std::string from;
    for (auto user : callee.users())
    {
        if (auto inst = llvm::dyn_cast<llvm::Instruction>(user))
        {
            from = inst->getFunction()->getName().str();
            break;
        }
    }

    // the functions that use a value: through constants and globals too (a class's table of functions)
    auto usersOf = [](llvm::Value *value) {
        std::vector<llvm::Function *> functions;
        std::set<llvm::Value *> seen;
        std::vector<llvm::Value *> work{value};
        while (!work.empty())
        {
            auto current = work.back();
            work.pop_back();
            for (auto user : current->users())
            {
                if (!seen.insert(user).second)
                {
                    continue;
                }

                if (auto inst = llvm::dyn_cast<llvm::Instruction>(user))
                {
                    functions.push_back(inst->getFunction());
                }
                else if (llvm::isa<llvm::Constant>(user))
                {
                    work.push_back(user); // a constant expression, a table, a global holding it
                }
            }
        }

        return functions;
    };

    // the shortest way back from it to a kernel
    std::vector<llvm::Function *> path;
    std::map<llvm::Function *, llvm::Function *> towardCallee;
    std::vector<llvm::Function *> queue;
    for (auto function : usersOf(&callee))
    {
        if (!towardCallee.count(function))
        {
            towardCallee[function] = nullptr;
            queue.push_back(function);
        }
    }

    for (size_t next = 0; next < queue.size(); next++)
    {
        auto function = queue[next];
        if (kernelNames.count(function->getName().str()))
        {
            for (auto step = function; step; step = towardCallee[step])
            {
                path.push_back(step);
            }

            from = path.back()->getName().str();
            break;
        }

        for (auto caller : usersOf(function))
        {
            if (!towardCallee.count(caller))
            {
                towardCallee[caller] = function;
                queue.push_back(caller);
            }
        }
    }

    std::string message = "a kernel calls '" + callee.getName().str() + "' (from '" + from +
                          "'), which does not run on the GPU";
    if (path.size() > 1)
    {
        message += "; the way there:";
        std::string last;
        for (auto function : path)
        {
            // the compiler's own functions show as what they are for
            auto raw = function->getName();
            auto compilerMade = isCompilerMade(raw);
            std::string name;
            if (raw.starts_with(".gpu_arrow_"))
            {
                // `.gpu_arrow_<start>_<end>`: where the arrow is in the source
                name = "the arrow kernel at " + raw.drop_front(sizeof(".gpu_arrow_") - 1).split('_').first.str();
            }
            else if (compilerMade && raw.contains("RangeError"))
            {
                name = "(throw RangeError)";
            }
            else if (compilerMade && raw.contains("TypeError"))
            {
                name = "(throw TypeError)";
            }
            else if (!compilerMade)
            {
                name = sourceName(raw);
            }
            if (name.empty())
            {
                continue;
            }

            if (name != last)
            {
                message += (last.empty() ? " " : " -> ") + name;
                last = name;
            }
        }
    }

    auto reason = unsupportedReason(path, callee);
    if (!reason.empty())
    {
        message += "; " + reason;
    }

    return message;
}

// `new Vec3(x, y, z)` in a kernel, and what a kernel's functions make so (an array literal of a known length too):
// GC_malloc has no GPU. An object a thread makes and keeps to itself lives on the thread's stack instead, where the
// GPU's optimizer turns its fields into registers. Each kernel that makes objects gets the functions it calls
// inlined (those that make objects, and those it hands one to), then each GC_malloc of a known size becomes a slot
// of the kernel's own (an alloca), zeroed where the GC_malloc was, as GC_malloc's memory is. Refused, each with an
// error, is what would let an object outlive its slot or its thread:
// - storing it into memory that is not another object the thread made (an array the launch gave the kernel, an
//   object's field the CPU has), passing it to a function that is not inlined (one that calls itself), returning it;
// - in a loop, keeping it in an object made outside the loop's pass, or a loop's object holding another for the
//   next pass (a chain).
// An object made in a loop that a variable keeps for the loop's next pass (`v = v.add(w)`) is copied, at the end of
// the pass, into a slot of the variable's own, so the next pass's object does not overwrite it.
llvm::Error lowerKernelObjects(llvm::Module &device, const std::set<std::string> &kernelNames)
{
    auto &context = device.getContext();
    // (-mm=rc's: the heap's malloc and calloc, the count word in front of what the code makes in the block, a word
    // of the slot like the rest)
    auto isMake = [](llvm::Function *function) {
        return function && function->isDeclaration() &&
               (function->getName() == "GC_malloc" || function->getName() == "GC_malloc_atomic" ||
                isHeapMake(function->getName()));
    };
    auto makeCalls = [&](llvm::Function &function) {
        llvm::SmallVector<llvm::CallInst *> calls;
        for (auto &instruction : llvm::instructions(function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(&instruction); call && isMake(call->getCalledFunction()))
            {
                calls.push_back(call);
            }
        }
        return calls;
    };

    // the functions that make objects, and those that call them, on up to the kernels
    std::set<llvm::Function *> makers;
    for (auto &function : device)
    {
        if (!function.isDeclaration() && !makeCalls(function).empty())
        {
            makers.insert(&function);
        }
    }

    if (makers.empty())
    {
        return llvm::Error::success();
    }

    for (auto changed = true; changed;)
    {
        changed = false;
        for (auto &function : device)
        {
            if (function.isDeclaration() || makers.count(&function))
            {
                continue;
            }

            for (auto &instruction : llvm::instructions(function))
            {
                auto call = llvm::dyn_cast<llvm::CallInst>(&instruction);
                if (call && call->getCalledFunction() && makers.count(call->getCalledFunction()))
                {
                    makers.insert(&function);
                    changed = true;
                    break;
                }
            }
        }
    }

    std::map<llvm::Function *, bool> callsItself;
    auto isRecursive = [&](llvm::Function *function) {
        auto found = callsItself.find(function);
        if (found == callsItself.end())
        {
            // (reachedFrom has its roots: whether what the function calls reaches it again)
            llvm::SmallVector<llvm::Function *> callees;
            for (auto &instruction : llvm::instructions(*function))
                if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
                    if (auto callee = call->getCalledFunction())
                        callees.push_back(callee);
            found = callsItself.insert({function, reachedFrom(callees).count(function) > 0}).first;
        }
        return found->second;
    };

    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder passBuilder;
    passBuilder.registerModuleAnalyses(mam);
    passBuilder.registerCGSCCAnalyses(cgam);
    passBuilder.registerFunctionAnalyses(fam);
    passBuilder.registerLoopAnalyses(lam);
    passBuilder.crossRegisterProxies(lam, fam, cgam, mam);

    // kernels whose objects go where the GPU cannot follow (a function it does not have)
    std::set<llvm::Function *> leftAlone;
    for (auto &kernelName : kernelNames)
    {
        auto kernel = device.getFunction(kernelName);
        if (!kernel || kernel->isDeclaration() || !makers.count(kernel))
        {
            continue;
        }

        // every call of the kernel's inlined but of a function that calls itself (one that makes objects is refused)
        for (auto depth = 0;; depth++)
        {
            llvm::SmallVector<llvm::CallInst *> calls;
            for (auto &instruction : llvm::instructions(*kernel))
            {
                auto call = llvm::dyn_cast<llvm::CallInst>(&instruction);
                auto callee = call ? call->getCalledFunction() : nullptr;
                if (!callee || callee->isDeclaration() || callee == kernel)
                {
                    continue;
                }

                if (isRecursive(callee))
                {
                    if (makers.count(callee))
                    {
                        return makeError("the kernel '" + kernelName + "' makes an object in a function that calls "
                                         "itself ('" + callee->getName() + "'): a kernel's objects are made in its "
                                         "functions inlined");
                    }

                    continue;
                }

                calls.push_back(call);
            }

            if (calls.empty())
            {
                break;
            }

            if (depth == 64)
            {
                return makeError("the kernel '" + kernelName + "' makes objects through more than 64 calls");
            }

            for (auto call : calls)
            {
                llvm::InlineFunctionInfo info;
                auto inlined = llvm::InlineFunction(*call, info);
                if (!inlined.isSuccess())
                {
                    return makeError(llvm::Twine("the kernel '") + kernelName +
                                     "' makes objects in a function that cannot be inlined (" +
                                     inlined.getFailureReason() + ")");
                }
            }
        }

        // its variables in registers, so that what holds an object is a value (a phi in a loop)
        llvm::FunctionPassManager passes;
        passes.addPass(llvm::SROAPass(llvm::SROAOptions::ModifyCFG));
        passes.run(*kernel, fam);
        fam.clear();

        auto sites = makeCalls(*kernel);
        if (sites.empty())
        {
            continue;
        }

        llvm::DominatorTree dominators(*kernel);
        llvm::LoopInfo loops(dominators);
        auto fail = [&](const llvm::Twine &what) {
            return makeError("the kernel '" + kernelName + "' " + what);
        };

        // each object's values: the pointer, and what is taken from it (a field's address, a select or a phi of it)
        struct Site
        {
            llvm::CallInst *call;
            uint64_t size;
            llvm::SmallPtrSet<llvm::Value *, 16> values;
            llvm::SmallVector<llvm::StoreInst *> storedBy;
        };

        std::vector<Site> objects;
        uint64_t largest = 0;
        auto unsupported = false;
        for (auto call : sites)
        {
            // calloc(count, size): their product
            auto size = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
            if (size && call->arg_size() == 2)
            {
                auto each = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
                size = each ? llvm::ConstantInt::get(size->getIntegerType(), size->getZExtValue() * each->getZExtValue())
                            : nullptr;
            }

            if (!size)
            {
                return fail("makes an array of a length known only when it runs, which a GPU thread cannot (make it "
                            "before the launch, or use gpuLocal<T>(n))");
            }

            if (size->getZExtValue() > 4096)
            {
                return fail("makes an object of " + llvm::Twine(size->getZExtValue()) +
                            " bytes, more than a GPU thread keeps on its stack (4096)");
            }

            Site site{call, size->getZExtValue(), {}, {}};
            largest = std::max(largest, site.size);
            llvm::SmallVector<llvm::Value *> work{call};
            site.values.insert(call);
            while (!work.empty())
            {
                auto value = work.pop_back_val();
                for (auto user : value->users())
                {
                    auto instruction = llvm::dyn_cast<llvm::Instruction>(user);
                    if (!instruction)
                    {
                        continue;
                    }

                    auto follow = [&](llvm::Value *derived) {
                        if (site.values.insert(derived).second)
                        {
                            work.push_back(derived);
                        }
                    };

                    if (llvm::isa<llvm::GetElementPtrInst>(instruction) || llvm::isa<llvm::CastInst>(instruction) ||
                        llvm::isa<llvm::SelectInst>(instruction) || llvm::isa<llvm::PHINode>(instruction) ||
                        llvm::isa<llvm::FreezeInst>(instruction) || llvm::isa<llvm::InsertValueInst>(instruction) ||
                        llvm::isa<llvm::ExtractValueInst>(instruction))
                    {
                        if (!llvm::isa<llvm::PtrToIntInst>(instruction))
                        {
                            follow(instruction);
                        }

                        continue;
                    }

                    if (auto load = llvm::dyn_cast<llvm::LoadInst>(instruction))
                    {
                        // a field holding another object: where that goes is checked too
                        if (load->getType()->isPointerTy() && load->getPointerOperand() == value)
                        {
                            follow(load);
                        }

                        continue;
                    }

                    if (auto store = llvm::dyn_cast<llvm::StoreInst>(instruction))
                    {
                        if (store->getValueOperand() == value)
                        {
                            site.storedBy.push_back(store);

                            // kept in an object MLIRGen put on the stack (an alloca): what is read back from that
                            // field is the object too (`h.n = new Node(); nodes[i].next = h.n`). A field reached by
                            // an index known only when it runs matches any read of a pointer from the object
                            auto &layout = device.getDataLayout();
                            int64_t storeOffset = 0;
                            auto storeBase = llvm::GetPointerBaseWithConstantOffset(store->getPointerOperand(),
                                                                                     storeOffset, layout);
                            auto stackObject =
                                llvm::dyn_cast<llvm::AllocaInst>(llvm::getUnderlyingObject(store->getPointerOperand()));
                            if (stackObject)
                            {
                                auto exact = storeBase == stackObject;
                                llvm::SmallVector<llvm::Value *> addresses{stackObject};
                                llvm::SmallPtrSet<llvm::Value *, 8> seenAddresses{stackObject};
                                while (!addresses.empty())
                                {
                                    auto address = addresses.pop_back_val();
                                    for (auto addressUser : address->users())
                                    {
                                        if (llvm::isa<llvm::GetElementPtrInst, llvm::CastInst, llvm::SelectInst,
                                                      llvm::PHINode>(addressUser))
                                        {
                                            if (seenAddresses.insert(addressUser).second)
                                            {
                                                addresses.push_back(addressUser);
                                            }
                                        }
                                        else if (auto read = llvm::dyn_cast<llvm::LoadInst>(addressUser);
                                                 read && read->getType()->isPointerTy())
                                        {
                                            int64_t readOffset = 0;
                                            auto readBase = llvm::GetPointerBaseWithConstantOffset(
                                                read->getPointerOperand(), readOffset, layout);
                                            if (!exact || readBase != stackObject || readOffset == storeOffset)
                                            {
                                                follow(read);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        continue;
                    }

                    if (llvm::isa<llvm::ICmpInst>(instruction) || llvm::isa<llvm::AtomicRMWInst>(instruction) ||
                        llvm::isa<llvm::AtomicCmpXchgInst>(instruction))
                    {
                        continue;
                    }

                    if (auto intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(instruction))
                    {
                        auto id = intrinsic->getIntrinsicID();
                        if (id == llvm::Intrinsic::memcpy || id == llvm::Intrinsic::memmove ||
                            id == llvm::Intrinsic::memset || id == llvm::Intrinsic::assume ||
                            intrinsic->isLifetimeStartOrEnd())
                        {
                            continue;
                        }
                    }

                    if (auto call = llvm::dyn_cast<llvm::CallInst>(instruction))
                    {
                        auto callee = call->getCalledFunction();
                        // a function the GPU does not have (a string's sprintf): left for the check of those, which
                        // names it
                        if (callee && callee->isDeclaration())
                        {
                            unsupported = true;
                            break;
                        }

                        return fail("hands an object it made to '" + (callee ? callee->getName() : "a function value") +
                                    "', which is not inlined (a function that calls itself): it would not know the "
                                    "object is the thread's own");
                    }

                    if (llvm::isa<llvm::ReturnInst>(instruction))
                    {
                        return fail("returns an object it made, which lives only while the thread runs");
                    }

                    return fail(llvm::Twine("uses an object it made as the GPU cannot (") + instruction->getOpcodeName() +
                                ")");
                }

                if (unsupported)
                {
                    break;
                }
            }

            if (unsupported)
            {
                break;
            }

            objects.push_back(std::move(site));
        }

        if (unsupported)
        {
            leftAlone.insert(kernel);
            continue;
        }

        auto siteOf = [&](llvm::Value *value) -> Site * {
            for (auto &object : objects)
            {
                if (object.values.count(value))
                {
                    return &object;
                }
            }
            return nullptr;
        };

        // where each object is stored: into another object the thread made (its field), or refused. The other may
        // be one MLIRGen put on the stack already (an object that does not escape the function it is made in, as
        // `new Ray(new Vec3(...), ...)`'s Ray): made where its header is first written (the alloca itself)
        std::set<Site *> holders;
        auto stackObjectLoop = [&](llvm::AllocaInst *alloca) -> llvm::Loop * {
            for (auto user : alloca->users())
            {
                if (auto store = llvm::dyn_cast<llvm::StoreInst>(user); store && store->getPointerOperand() == alloca)
                {
                    return loops.getLoopFor(store->getParent());
                }
            }

            return nullptr;
        };

        for (auto &object : objects)
        {
            auto loop = loops.getLoopFor(object.call->getParent());
            for (auto store : object.storedBy)
            {
                auto target = llvm::getUnderlyingObject(store->getPointerOperand());
                auto holder = siteOf(target);
                auto stackObject = llvm::dyn_cast<llvm::AllocaInst>(target);
                if (!holder && !stackObject)
                {
                    return fail("stores an object it made where the thread does not keep it (an array or an object "
                                "the launch gave it): the object lives only while the thread runs; copy its fields "
                                "instead");
                }

                if (loop &&
                    (holder ? loops.getLoopFor(holder->call->getParent()) : stackObjectLoop(stackObject)) != loop)
                {
                    return fail("keeps an object it made in a loop in an object made outside the loop's pass: each "
                                "pass's object would be the same; make both in the loop, or copy its fields");
                }

                if (holder)
                {
                    holders.insert(holder);
                }
            }
        }

        // a loop's variable that keeps an object made in the loop for its next pass: a phi in the loop's header,
        // taking it from inside the loop. Each such phi gets a slot of its own, which the pass's object is copied
        // into at the end of the pass (through a slot of the edge's, as the phis take their values at once)
        struct Carried
        {
            llvm::PHINode *phi;
            unsigned incoming;
        };

        std::map<llvm::BasicBlock *, std::vector<Carried>> carriedFrom;
        for (auto &object : objects)
        {
            for (auto value : object.values)
            {
                auto phi = llvm::dyn_cast<llvm::PHINode>(value);
                auto loop = phi ? loops.getLoopFor(phi->getParent()) : nullptr;
                if (!loop || loop->getHeader() != phi->getParent() || !loop->contains(object.call->getParent()))
                {
                    continue;
                }

                if (!object.storedBy.empty() || holders.count(&object))
                {
                    return fail("keeps objects it made in a loop, one holding another, for the loop's next pass (a "
                                "chain): a GPU thread's objects each have one slot");
                }

                for (unsigned incoming = 0; incoming < phi->getNumIncomingValues(); incoming++)
                {
                    auto from = phi->getIncomingBlock(incoming);
                    if (loop->contains(from) && siteOf(phi->getIncomingValue(incoming)))
                    {
                        auto &carried = carriedFrom[from];
                        if (llvm::none_of(carried, [&](Carried &entry) {
                                return entry.phi == phi && entry.incoming == incoming;
                            }))
                        {
                            carried.push_back({phi, incoming});
                        }
                    }
                }
            }
        }

        auto bytes = llvm::ArrayType::get(llvm::Type::getInt8Ty(context), largest);
        // a builder of its own each time: the entry's first instruction may be an object's call, erased below
        auto slotFor = [&](const llvm::Twine &name) {
            auto &entry = kernel->getEntryBlock();
            llvm::IRBuilder<> entryBuilder(&entry, entry.getFirstInsertionPt());
            auto slot = entryBuilder.CreateAlloca(bytes, nullptr, name);
            slot->setAlignment(llvm::Align(16));
            return slot;
        };

        std::map<llvm::PHINode *, llvm::AllocaInst *> phiSlots;
        for (auto &[from, carried] : carriedFrom)
        {
            for (auto &entry : carried)
            {
                for (auto &other : carried)
                {
                    if (&other != &entry && other.phi != entry.phi &&
                        other.phi->getIncomingValue(other.incoming) == entry.phi->getIncomingValue(entry.incoming))
                    {
                        return fail("keeps one object it made in a loop in two variables for the loop's next pass: "
                                    "each variable's object would be a copy of its own");
                    }
                }
            }

            llvm::IRBuilder<> builder(from->getTerminator());
            std::vector<llvm::AllocaInst *> edgeSlots;
            for (auto &entry : carried)
            {
                auto edgeSlot = slotFor(".gpu.object.pass");
                builder.CreateMemCpy(edgeSlot, llvm::Align(16), entry.phi->getIncomingValue(entry.incoming),
                                     llvm::MaybeAlign(), largest);
                edgeSlots.push_back(edgeSlot);
            }

            for (auto [index, entry] : llvm::enumerate(carried))
            {
                auto &phiSlot = phiSlots[entry.phi];
                if (!phiSlot)
                {
                    phiSlot = slotFor(".gpu.object.kept");
                }

                builder.CreateMemCpy(phiSlot, llvm::Align(16), edgeSlots[index], llvm::Align(16), largest);
                entry.phi->setIncomingValue(entry.incoming, phiSlot);
            }
        }

        // each object's slot, zeroed where it is made
        for (auto &object : objects)
        {
            auto slot = slotFor(".gpu.object");
            llvm::IRBuilder<> builder(object.call);
            builder.CreateMemSet(slot, builder.getInt8(0), object.size, llvm::Align(16));
            object.call->replaceAllUsesWith(slot);
            object.call->eraseFromParent();
        }
    }

    // what no kernel calls (a class's `..new`, which its vtable holds): it does not run on the GPU
    for (auto &function : device)
    {
        if (leftAlone.count(&function))
        {
            continue;
        }

        for (auto call : makeCalls(function))
        {
            llvm::IRBuilder<> builder(call);
            builder.CreateIntrinsic(llvm::Intrinsic::trap, {});
            call->replaceAllUsesWith(llvm::ConstantPointerNull::get(llvm::cast<llvm::PointerType>(call->getType())));
            call->eraseFromParent();
        }
    }

    return llvm::Error::success();
}

// C's strcmp in the device module: bytes compared as unsigned, up to the first that differs or the end of both
void defineDeviceStrcmp(llvm::Function &function)
{
    auto &context = function.getContext();
    function.setLinkage(llvm::GlobalValue::InternalLinkage);
    auto entry = llvm::BasicBlock::Create(context, "entry", &function);
    auto loop = llvm::BasicBlock::Create(context, "loop", &function);
    auto next = llvm::BasicBlock::Create(context, "next", &function);
    auto done = llvm::BasicBlock::Create(context, "done", &function);
    auto left = function.getArg(0);
    auto right = function.getArg(1);
    auto i8 = llvm::Type::getInt8Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);

    llvm::IRBuilder<> builder(entry);
    builder.CreateBr(loop);

    builder.SetInsertPoint(loop);
    auto index = builder.CreatePHI(i64, 2);
    index->addIncoming(builder.getInt64(0), entry);
    auto leftByte = builder.CreateLoad(i8, builder.CreateGEP(i8, left, index));
    auto rightByte = builder.CreateLoad(i8, builder.CreateGEP(i8, right, index));
    auto differ = builder.CreateICmpNE(leftByte, rightByte);
    auto end = builder.CreateICmpEQ(leftByte, builder.getInt8(0));
    builder.CreateCondBr(builder.CreateOr(differ, end), done, next);

    builder.SetInsertPoint(next);
    index->addIncoming(builder.CreateAdd(index, builder.getInt64(1)), next);
    builder.CreateBr(loop);

    builder.SetInsertPoint(done);
    auto result = builder.CreateSub(builder.CreateZExt(leftByte, function.getReturnType()),
                                    builder.CreateZExt(rightByte, function.getReturnType()));
    builder.CreateRet(result);
}

// C's memcmp (and bcmp, which LLVM makes of one asked only for equality) in the device module: bytes compared as
// unsigned, up to the first that differs or `count` of them
void defineDeviceMemcmp(llvm::Function &function)
{
    auto &context = function.getContext();
    function.setLinkage(llvm::GlobalValue::InternalLinkage);
    auto entry = llvm::BasicBlock::Create(context, "entry", &function);
    auto loop = llvm::BasicBlock::Create(context, "loop", &function);
    auto body = llvm::BasicBlock::Create(context, "body", &function);
    auto next = llvm::BasicBlock::Create(context, "next", &function);
    auto differ = llvm::BasicBlock::Create(context, "differ", &function);
    auto same = llvm::BasicBlock::Create(context, "same", &function);
    auto left = function.getArg(0);
    auto right = function.getArg(1);
    auto count = function.getArg(2);
    auto i8 = llvm::Type::getInt8Ty(context);

    llvm::IRBuilder<> builder(entry);
    builder.CreateBr(loop);

    builder.SetInsertPoint(loop);
    auto index = builder.CreatePHI(count->getType(), 2);
    index->addIncoming(llvm::ConstantInt::get(count->getType(), 0), entry);
    builder.CreateCondBr(builder.CreateICmpULT(index, count), body, same);

    builder.SetInsertPoint(body);
    auto leftByte = builder.CreateLoad(i8, builder.CreateGEP(i8, left, index));
    auto rightByte = builder.CreateLoad(i8, builder.CreateGEP(i8, right, index));
    builder.CreateCondBr(builder.CreateICmpNE(leftByte, rightByte), differ, next);

    builder.SetInsertPoint(next);
    index->addIncoming(builder.CreateAdd(index, llvm::ConstantInt::get(count->getType(), 1)), next);
    builder.CreateBr(loop);

    builder.SetInsertPoint(differ);
    builder.CreateRet(builder.CreateSub(builder.CreateZExt(leftByte, function.getReturnType()),
                                        builder.CreateZExt(rightByte, function.getReturnType())));

    builder.SetInsertPoint(same);
    builder.CreateRet(llvm::ConstantInt::get(function.getReturnType(), 0));
}

// A function that calls itself (or a cycle of functions that call each other), called by a kernel, that makes
// objects, calls Math.random or reads the program's variables: what those need goes through the functions the
// kernel calls inlined (lowerKernelObjects, lowerHidden), and a call of itself cannot be. So in each such kernel the
// calls on the way to the cycle, and the cycle's own, are inlined, up to RECURSION_DEPTH of the cycle's calls deep,
// what each copy is given folded as it is inlined: a depth the function counts in an argument from a constant
// (`depth >= maxDepth ? ... : traceRay(..., depth + 1)`) ends the copies by itself. A call left deeper than that is
// RECURSION_STUB: reached, it records a fault (FAULT_DEEP), which stops the program after the kernel, and gives
// zeroes (an object of the GPU's own for an object, skippedRead). Copies past RECURSION_BUDGET instructions are an
// error. Other recursion (of numbers alone) is left to the GPU's own calls.
llvm::Error unrollKernelRecursion(llvm::Module &device, const std::set<std::string> &kernelNames)
{
    auto calleeOf = [](llvm::CallBase *call) {
        return llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts());
    };

    // what must be inlined: made objects, Math.random, the program's variables
    auto needsInlining = [&](llvm::Function &function) {
        for (auto &instruction : llvm::instructions(function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
            {
                auto callee = calleeOf(call);
                if (callee && callee->isDeclaration() &&
                    (callee->getName() == "GC_malloc" || callee->getName() == "GC_malloc_atomic" ||
                     isHeapMake(callee->getName()) || callee->getName() == RANDOM_FUNCTION))
                {
                    return true;
                }

                // a gpuLocal array or a typed array's view, made a slot of the function later: each call's own
                // only in a copy (stackKernelRecursion's frames are of the slots there are when it runs)
                if (callee && callee->isDeclaration() &&
                    (callee->getName().starts_with("__tslang_gpu_local|") ||
                     callee->getName().starts_with("__tslang_gpu_view|")))
                {
                    return true;
                }
            }

            // (a variable the CPU writes too: the host's functions are still here, so isKernelVariable cannot say)
            if (auto load = llvm::dyn_cast<llvm::LoadInst>(&instruction))
            {
                if (auto global = llvm::dyn_cast<llvm::GlobalVariable>(load->getPointerOperand()->stripPointerCasts());
                    global && !global->isConstant() && !global->isDeclaration() &&
                    isKernelVariableName(global->getName()))
                {
                    return true;
                }
            }
        }

        return false;
    };

    std::map<llvm::Function *, bool> recursive;
    auto isRecursive = [&](llvm::Function *function) {
        auto found = recursive.find(function);
        if (found == recursive.end())
        {
            llvm::SmallVector<llvm::Function *> callees;
            for (auto &instruction : llvm::instructions(*function))
                if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
                    if (auto callee = calleeOf(call))
                        callees.push_back(callee);
            found = recursive.insert({function, reachedFrom(callees).count(function) > 0}).first;
        }

        return found->second;
    };

    // the cycles to inline: recursive functions that reach what needs it
    std::set<llvm::Function *> cycles;
    for (auto &function : device)
    {
        if (function.isDeclaration() || !isRecursive(&function))
        {
            continue;
        }

        for (auto reached : reachedFrom({&function}))
        {
            // (an array's growing on a write past its end is not made on the GPU: recordKernelFaults records it)
            if (reached->getName().starts_with(".array_grow."))
            {
                continue;
            }

            if (needsInlining(*reached))
            {
                cycles.insert(&function);
                break;
            }
        }
    }

    if (cycles.empty())
    {
        return llvm::Error::success();
    }

    std::map<llvm::Function *, bool> leads;
    auto leadsToCycle = [&](llvm::Function *function) {
        auto found = leads.find(function);
        if (found == leads.end())
        {
            auto reached = reachedFrom({function});
            found = leads
                        .insert({function, llvm::any_of(cycles, [&](llvm::Function *cycle) {
                                     return reached.count(cycle) > 0;
                                 })})
                        .first;
        }

        return found->second;
    };

    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder passBuilder;
    passBuilder.registerModuleAnalyses(mam);
    passBuilder.registerCGSCCAnalyses(cgam);
    passBuilder.registerFunctionAnalyses(fam);
    passBuilder.registerLoopAnalyses(lam);
    passBuilder.crossRegisterProxies(lam, fam, cgam, mam);

    auto &context = device.getContext();
    // a call's depth: how many calls of each function of a cycle are inlined on the way to it, as the call's
    // metadata, { function, count } pairs (a cycle of three, traceRay -> shade -> getReflectionColor, is as deep as
    // traceRay's calls)
    using Depths = std::map<llvm::Function *, unsigned>;
    auto depthKind = context.getMDKindID("tslang.gpu.depth");
    auto depthsOf = [&](llvm::CallBase *call) {
        Depths depths;
        if (auto node = call->getMetadata(depthKind))
        {
            for (unsigned operand = 0; operand + 1 < node->getNumOperands(); operand += 2)
            {
                depths[llvm::mdconst::extract<llvm::Function>(node->getOperand(operand))] =
                    (unsigned)llvm::mdconst::extract<llvm::ConstantInt>(node->getOperand(operand + 1))->getZExtValue();
            }
        }

        return depths;
    };

    auto setDepths = [&](llvm::CallBase *call, const Depths &depths) {
        llvm::SmallVector<llvm::Metadata *> operands;
        for (auto &[function, count] : depths)
        {
            operands.push_back(llvm::ConstantAsMetadata::get(function));
            operands.push_back(
                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(llvm::Type::getInt32Ty(context), count)));
        }

        call->setMetadata(depthKind, llvm::MDNode::get(context, operands));
    };

    auto tooDeep = device.getOrInsertFunction(RECURSION_STUB, llvm::FunctionType::get(llvm::Type::getVoidTy(context), false));
    for (auto &kernelName : kernelNames)
    {
        auto kernel = device.getFunction(kernelName);
        if (!kernel || kernel->isDeclaration() || !leadsToCycle(kernel))
        {
            continue;
        }

        for (;;)
        {
            llvm::SmallVector<llvm::CallInst *> calls;
            for (auto &instruction : llvm::instructions(*kernel))
            {
                auto call = llvm::dyn_cast<llvm::CallInst>(&instruction);
                auto callee = call ? calleeOf(call) : nullptr;
                if (callee && !callee->isDeclaration() && callee != kernel && leadsToCycle(callee))
                {
                    calls.push_back(call);
                }
            }

            if (calls.empty())
            {
                break;
            }

            for (auto call : calls)
            {
                auto callee = calleeOf(call);
                auto inCycle = isRecursive(callee);
                auto depths = depthsOf(call);
                if (inCycle && ++depths[callee] > RECURSION_DEPTH)
                {
                    llvm::IRBuilder<> builder(call);
                    builder.CreateCall(tooDeep);
                    if (!call->getType()->isVoidTy())
                    {
                        call->replaceAllUsesWith(skippedRead(device, call->getType()));
                    }

                    call->eraseFromParent();
                    continue;
                }

                llvm::InlineFunctionInfo info;
                auto inlined = llvm::InlineFunction(*call, info);
                if (!inlined.isSuccess())
                {
                    return makeError(llvm::Twine("the kernel '") + kernelName + "' calls '" + callee->getName() +
                                     "', which calls itself, and the call cannot be inlined (" +
                                     inlined.getFailureReason() + ")");
                }

                for (auto site : info.InlinedCallSites)
                {
                    setDepths(site, depths);
                }
            }

            // each copy's arguments folded: the branches its depth does not take go, with their calls
            // (its variables in registers first: the arguments go through the copy's slots)
            llvm::FunctionPassManager passes;
            passes.addPass(llvm::SROAPass(llvm::SROAOptions::ModifyCFG));
            passes.addPass(llvm::InstSimplifyPass());
            passes.addPass(llvm::SimplifyCFGPass());
            passes.run(*kernel, fam);
            fam.clear();

            if (kernel->getInstructionCount() > RECURSION_BUDGET)
            {
                return makeError("the kernel '" + kernelName + "' calls a function that calls itself (on the way to "
                                 "objects it makes, Math.random or the program's variables), whose copies, inlined "
                                 "up to " + llvm::Twine(RECURSION_DEPTH) + " calls deep, are more than " +
                                 llvm::Twine(RECURSION_BUDGET) + " instructions: count its depth in an argument "
                                 "from a constant, so that the copies end by themselves, or write it as a loop");
            }
        }

        for (auto &instruction : llvm::instructions(*kernel))
        {
            instruction.setMetadata(depthKind, nullptr);
        }
    }

    return llvm::Error::success();
}

// A function that calls itself, made a loop over a stack of its own: `function` (which calls itself only, directly)
// is rewritten in place. Its values that live past a block (and its arguments) go to slots (DemoteRegToStack), and
// its slots are the fields of a frame; the frames are an array, [depth x frame], and `sp` the frame of the call
// running. A call of itself stores which call it is in the frame, moves to the next frame, stores the arguments
// there and goes to the start; a return stores the value, and goes back to the frame before, to the place after
// the call it says (a switch), or, from the first frame, returns. A call with the stack full records a fault
// (STACK_STUB), which stops the program after the kernel, and gives zeroes. The GPU's own calls (CUDA's stack is
// 1 KB a thread, about 40 calls) and Intel's code for them (divergent recursion that gives wrong values) are not
// used. False when the function is not one of the shapes this rewrites (it is left as it is).
static bool stackRecursion(llvm::Function &function)
{
    auto &context = function.getContext();
    auto &layout = function.getParent()->getDataLayout();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);

    if (function.isVarArg() || function.isDeclaration())
    {
        return false;
    }

    llvm::SmallVector<llvm::CallInst *> selfCalls;
    for (auto &instruction : llvm::instructions(function))
    {
        if (llvm::isa<llvm::InvokeInst>(instruction) || llvm::isa<llvm::CallBrInst>(instruction))
        {
            return false;
        }

        if (auto alloca = llvm::dyn_cast<llvm::AllocaInst>(&instruction))
        {
            // a slot of a size known here, at the start (its frame's field)
            if (alloca->getParent() != &function.getEntryBlock() || !alloca->isStaticAlloca())
            {
                return false;
            }
        }

        if (auto call = llvm::dyn_cast<llvm::CallInst>(&instruction))
        {
            if (call->getCalledOperand()->stripPointerCasts() == &function)
            {
                if (call->getCalledOperand() != &function || call->isMustTailCall())
                {
                    return false;
                }

                selfCalls.push_back(call);
            }
        }
    }

    if (selfCalls.empty())
    {
        return false;
    }

    // the slots first, so that they stay in the start's block when it is split at a call
    auto &start = function.getEntryBlock();
    llvm::SmallVector<llvm::AllocaInst *> startSlots;
    for (auto &instruction : start)
        if (auto alloca = llvm::dyn_cast<llvm::AllocaInst>(&instruction))
            startSlots.push_back(alloca);
    for (auto alloca : llvm::reverse(startSlots))
    {
        alloca->moveBefore(start.getFirstInsertionPt());
    }

    // the slots' lifetimes go: a slot is a frame's field
    for (auto &block : function)
    {
        for (auto &instruction : llvm::make_early_inc_range(block))
        {
            if (auto intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&instruction); intrinsic && intrinsic->isLifetimeStartOrEnd())
            {
                intrinsic->eraseFromParent();
            }
        }
    }

    // each call of itself in a block of its own, [call, br]: what is computed before it and used after is in
    // another block, so it goes to a slot below
    for (auto call : selfCalls)
    {
        if (call != &call->getParent()->front())
        {
            llvm::SplitBlock(call->getParent(), call);
        }

        llvm::SplitBlock(call->getParent(), call->getNextNode());
    }

    // the values that live past their block to slots: the phis first, then the rest
    llvm::SmallVector<llvm::PHINode *> phis;
    for (auto &block : function)
        for (auto &phi : block.phis())
            phis.push_back(&phi);
    for (auto phi : phis)
    {
        llvm::DemotePHIToStack(phi);
    }

    llvm::SmallVector<llvm::Instruction *> crossing;
    for (auto &block : function)
    {
        for (auto &instruction : block)
        {
            if (!llvm::isa<llvm::AllocaInst>(instruction) && instruction.isUsedOutsideOfBlock(&block))
            {
                crossing.push_back(&instruction);
            }
        }
    }

    for (auto instruction : crossing)
    {
        llvm::DemoteRegToStack(*instruction);
    }

    // the arguments to slots too: each use a load of its slot
    auto oldEntry = &function.getEntryBlock();
    llvm::SmallVector<llvm::AllocaInst *> argumentSlots;
    for (auto &argument : function.args())
    {
        auto slot = new llvm::AllocaInst(argument.getType(), layout.getAllocaAddrSpace(), argument.getName() + ".slot",
                                         oldEntry->getFirstInsertionPt());
        argumentSlots.push_back(slot);
        for (auto &use : llvm::make_early_inc_range(argument.uses()))
        {
            auto user = llvm::cast<llvm::Instruction>(use.getUser());
            auto load = new llvm::LoadInst(argument.getType(), slot, argument.getName() + ".arg", user->getIterator());
            use.set(load);
        }
    }

    // the frame: the arguments, and each slot that lives across a call of itself (stored on a way to the call, read
    // on a way from it), then which call of itself it made (the place to go back to). The other slots are the
    // function's own, left for SROA to make registers of
    auto reachable = [](llvm::BasicBlock *from, bool forward) {
        std::set<llvm::BasicBlock *> found;
        llvm::SmallVector<llvm::BasicBlock *> work{from};
        while (!work.empty())
        {
            auto block = work.pop_back_val();
            if (!found.insert(block).second)
                continue;
            if (forward)
                for (auto next : llvm::successors(block))
                    work.push_back(next);
            else
                for (auto previous : llvm::predecessors(block))
                    work.push_back(previous);
        }

        return found;
    };

    std::vector<std::pair<std::set<llvm::BasicBlock *>, std::set<llvm::BasicBlock *>>> aroundCalls;
    for (auto call : selfCalls)
    {
        // the call's block is [call, (its value's store), br]: before it, the blocks that reach it; after it, the
        // blocks it reaches (its own again when a loop comes back to it)
        auto block = call->getParent();
        std::set<llvm::BasicBlock *> before;
        for (auto previous : llvm::predecessors(block))
        {
            auto reached = reachable(previous, false);
            before.insert(reached.begin(), reached.end());
        }

        std::set<llvm::BasicBlock *> after;
        for (auto next : llvm::successors(block))
        {
            auto reached = reachable(next, true);
            after.insert(reached.begin(), reached.end());
        }

        aroundCalls.push_back({std::move(before), std::move(after)});
    }

    auto livesAcrossCall = [&](llvm::AllocaInst *slot) {
        for (auto [number, call] : llvm::enumerate(selfCalls))
        {
            auto &[before, after] = aroundCalls[number];
            auto stored = false;
            auto read = false;
            for (auto user : slot->users())
            {
                auto instruction = llvm::cast<llvm::Instruction>(user);
                auto block = instruction->getParent();
                auto isLoad = llvm::isa<llvm::LoadInst>(instruction);
                auto isStore = llvm::isa<llvm::StoreInst>(instruction) &&
                               llvm::cast<llvm::StoreInst>(instruction)->getPointerOperand() == slot;
                // (its address taken: what it holds may change anywhere)
                if (!isLoad && !isStore)
                {
                    return true;
                }

                // (in the call's own block, a store is its value's, after the call)
                if (isStore && (before.count(block) || (block == call->getParent() && after.count(block))))
                    stored = true;
                if (isLoad && after.count(block))
                    read = true;
            }

            if (stored && read)
            {
                return true;
            }
        }

        return false;
    };

    llvm::SmallVector<llvm::AllocaInst *> slots;
    llvm::SmallVector<llvm::AllocaInst *> ownSlots;
    for (auto &instruction : *oldEntry)
    {
        if (auto alloca = llvm::dyn_cast<llvm::AllocaInst>(&instruction))
        {
            auto isArgument = llvm::is_contained(argumentSlots, alloca);
            (isArgument || livesAcrossCall(alloca) ? slots : ownSlots).push_back(alloca);
        }
    }

    llvm::SmallVector<llvm::Type *> fields;
    for (auto slot : slots)
    {
        auto count = llvm::cast<llvm::ConstantInt>(slot->getArraySize())->getZExtValue();
        fields.push_back(count == 1 ? slot->getAllocatedType() : llvm::ArrayType::get(slot->getAllocatedType(), count));
    }

    auto resumeField = (unsigned)fields.size();
    fields.push_back(i32);
    auto frameType = llvm::StructType::create(context, fields, (function.getName() + ".gpu.frame").str());
    auto frameBytes = layout.getTypeAllocSize(frameType).getFixedValue();
    auto depth = (uint64_t)STACK_BYTES / (frameBytes ? frameBytes : 1);
    depth = std::max<uint64_t>(STACK_DEPTH_MIN, std::min<uint64_t>(STACK_DEPTH_MAX, depth));
    auto stackType = llvm::ArrayType::get(frameType, depth);

    // the new start: the stack, its top, the value a return gives; the arguments into the first frame
    auto entry = llvm::BasicBlock::Create(context, "stack.entry", &function, oldEntry);
    llvm::IRBuilder<> builder(entry);
    auto stack = builder.CreateAlloca(stackType, nullptr, "stack");
    auto sp = builder.CreateAlloca(i32, nullptr, "stack.sp");
    auto returnType = function.getReturnType();
    llvm::AllocaInst *returned = returnType->isVoidTy() ? nullptr : builder.CreateAlloca(returnType, nullptr, "stack.returned");
    auto field = [&](llvm::IRBuilder<> &at, llvm::Value *frame, unsigned index) {
        return at.CreateInBoundsGEP(stackType, stack, {at.getInt32(0), frame, at.getInt32(index)});
    };
    builder.CreateStore(builder.getInt32(0), sp);
    for (auto [index, argument] : llvm::enumerate(function.args()))
    {
        auto at = (unsigned)(std::find(slots.begin(), slots.end(), argumentSlots[index]) - slots.begin());
        builder.CreateStore(&argument, field(builder, builder.getInt32(0), at));
    }

    // every way back in goes through one block, `dispatch`: to the start (state -1) or to the place after call k
    // (state k), so that the loop has one head (a loop entered at more than one place is irreducible, which the
    // SPIR-V structurizer and Intel's compiler get wrong)
    auto state = builder.CreateAlloca(i32, nullptr, "stack.state");
    builder.CreateStore(builder.getInt32(-1), state);
    auto dispatch = llvm::BasicBlock::Create(context, "stack.dispatch", &function, oldEntry);
    auto toOldEntry = builder.CreateBr(dispatch);
    // (the function's own slots at the start, which the calls do not come back to)
    for (auto slot : ownSlots)
    {
        slot->moveBefore(toOldEntry->getIterator());
    }

    // each call of itself: the stack full, or its next frame and the start
    auto tooDeep = function.getParent()->getOrInsertFunction(
        STACK_STUB, llvm::FunctionType::get(llvm::Type::getVoidTy(context), {i64}, false));
    llvm::SmallVector<llvm::BasicBlock *> resumes;
    for (auto [number, call] : llvm::enumerate(selfCalls))
    {
        auto callBlock = call->getParent();
        // after the call: [the value stored to its slot, br]
        auto resume = llvm::SplitBlock(callBlock, call->getNextNode());
        resume->setName("stack.resume");
        resumes.push_back(resume);
        if (!returnType->isVoidTy())
        {
            llvm::IRBuilder<> at(resume, resume->getFirstInsertionPt());
            call->replaceAllUsesWith(at.CreateLoad(returnType, returned, "stack.value"));
        }

        auto full = llvm::BasicBlock::Create(context, "stack.full", &function, resume);
        auto push = llvm::BasicBlock::Create(context, "stack.push", &function, resume);
        callBlock->getTerminator()->eraseFromParent();
        llvm::IRBuilder<> at(callBlock);
        auto top = at.CreateLoad(i32, sp, "stack.top");
        auto next = at.CreateAdd(top, at.getInt32(1), "stack.next");
        at.CreateCondBr(at.CreateICmpUGE(next, at.getInt32((uint32_t)depth)), full, push);

        at.SetInsertPoint(full);
        at.CreateCall(tooDeep, {at.getInt64(depth)});
        if (returned)
        {
            at.CreateStore(skippedRead(*function.getParent(), returnType), returned);
        }

        at.CreateStore(at.getInt32((uint32_t)number), state);
        at.CreateBr(dispatch);

        at.SetInsertPoint(push);
        at.CreateStore(at.getInt32((uint32_t)number), field(at, top, resumeField));
        at.CreateStore(next, sp);
        for (auto [index, argument] : llvm::enumerate(call->args()))
        {
            auto slot = (unsigned)(std::find(slots.begin(), slots.end(), argumentSlots[index]) - slots.begin());
            at.CreateStore(argument.get(), field(at, next, slot));
        }

        at.CreateStore(at.getInt32(-1), state);
        at.CreateBr(dispatch);
        call->eraseFromParent();
    }

    // each return: to the frame before and the place after its call, or, from the first frame, out
    llvm::SmallVector<llvm::ReturnInst *> returns;
    for (auto &block : function)
        if (auto ret = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator()))
            returns.push_back(ret);

    auto exit = llvm::BasicBlock::Create(context, "stack.exit", &function);
    auto pop = llvm::BasicBlock::Create(context, "stack.pop", &function);
    for (auto ret : returns)
    {
        llvm::IRBuilder<> at(ret);
        if (returned)
        {
            at.CreateStore(ret->getReturnValue(), returned);
        }

        auto top = at.CreateLoad(i32, sp, "stack.top");
        at.CreateCondBr(at.CreateICmpEQ(top, at.getInt32(0)), exit, pop);
        ret->eraseFromParent();
    }

    builder.SetInsertPoint(exit);
    if (returned)
        builder.CreateRet(builder.CreateLoad(returnType, returned, "stack.result"));
    else
        builder.CreateRetVoid();

    builder.SetInsertPoint(pop);
    auto top = builder.CreateLoad(i32, sp, "stack.top");
    auto before = builder.CreateSub(top, builder.getInt32(1), "stack.before");
    builder.CreateStore(before, sp);
    auto which = builder.CreateLoad(i32, field(builder, before, resumeField), "stack.call");
    builder.CreateStore(which, state);
    builder.CreateBr(dispatch);

    builder.SetInsertPoint(dispatch);
    auto toResume = builder.CreateSwitch(builder.CreateLoad(i32, state, "stack.go"), oldEntry, resumes.size());
    for (auto [number, resume] : llvm::enumerate(resumes))
    {
        toResume->addCase(builder.getInt32((uint32_t)number), resume);
    }

    // the slots are the running call's frame's fields: each use the field of the frame on top at that point
    for (auto [index, slot] : llvm::enumerate(slots))
    {
        for (auto &use : llvm::make_early_inc_range(slot->uses()))
        {
            auto user = llvm::cast<llvm::Instruction>(use.getUser());
            llvm::IRBuilder<> at(user);
            auto frame = at.CreateLoad(i32, sp, "stack.top");
            use.set(field(at, frame, (unsigned)index));
        }

        slot->eraseFromParent();
    }

    return true;
}

// The functions that call themselves which the kernels call (those that do not make objects, call Math.random or
// read the program's variables: unrollKernelRecursion inlined those), each a loop over a stack of its own
// (stackRecursion). A cycle of functions that call each other is one: each of them that is called from outside it
// gets a copy, the cycle's other functions inlined into it until it calls only itself. A kernel that waits at
// gpuBarrier keeps the GPU's own calls (its faults are not recorded), as does a cycle that does not come to calling
// only itself in 8 rounds of inlining.
llvm::Error stackKernelRecursion(llvm::Module &device, const std::set<std::string> &kernelNames,
                                 llvm::raw_ostream &messages)
{
    auto calleeOf = [](llvm::CallBase *call) {
        return llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts());
    };

    llvm::SmallVector<llvm::Function *> kernels;
    llvm::SmallVector<llvm::Function *> barrierKernels;
    for (auto &kernelName : kernelNames)
    {
        if (auto kernel = device.getFunction(kernelName); kernel && !kernel->isDeclaration())
        {
            (reachesBarrier(kernel) ? barrierKernels : kernels).push_back(kernel);
        }
    }

    auto reached = reachedFrom(kernels);
    auto reachedByBarrier = reachedFrom(barrierKernels);
    // a function left to the GPU's own calls: said, as those fail deep (CUDA's stack, about 40 calls) or give wrong
    // values (Intel's, with threads at depths of their own)
    auto keepsGpuCalls = [&messages](llvm::Function *function, llvm::StringRef why) {
        llvm::WithColor::warning(messages, "tslang")
            << "'" << function->getName() << "' calls itself and runs on the GPU with the GPU's own calls, as " << why
            << ": those fail deep (CUDA's stack is about 40 calls) and Intel's give wrong values when the threads go "
               "to depths of their own (docs/gpu.md, \"Functions that call themselves\")\n";
    };
    std::map<llvm::Function *, std::set<llvm::Function *>> reachOf;
    auto reach = [&](llvm::Function *function) -> const std::set<llvm::Function *> & {
        auto found = reachOf.find(function);
        if (found == reachOf.end())
        {
            llvm::SmallVector<llvm::Function *> callees;
            for (auto &instruction : llvm::instructions(*function))
                if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
                    if (auto callee = calleeOf(call))
                        callees.push_back(callee);
            found = reachOf.insert({function, reachedFrom(callees)}).first;
        }

        return found->second;
    };

    // the cycles, each once (those the barrier kernels reach too, to say so)
    std::set<llvm::Function *> seen;
    std::vector<std::set<llvm::Function *>> cycles;
    auto all = reached;
    all.insert(reachedByBarrier.begin(), reachedByBarrier.end());
    for (auto function : all)
    {
        if (seen.count(function) || !reach(function).count(function))
        {
            continue;
        }

        std::set<llvm::Function *> cycle{function};
        for (auto other : reach(function))
        {
            if (other != function && reach(other).count(function))
            {
                cycle.insert(other);
            }
        }

        seen.insert(cycle.begin(), cycle.end());
        if (llvm::none_of(cycle, [&](llvm::Function *member) {
                return reachedByBarrier.count(member) > 0 || kernelNames.count(member->getName().str()) > 0;
            }))
        {
            cycles.push_back(std::move(cycle));
        }
        else
        {
            keepsGpuCalls(function, "a kernel that waits at gpuBarrier calls it, or it is a kernel");
        }
    }

    for (auto &cycle : cycles)
    {
        // the calls into the cycle from outside it, by the function they call
        std::map<llvm::Function *, llvm::SmallVector<llvm::CallBase *>> entries;
        for (auto &caller : device)
        {
            if (caller.isDeclaration() || cycle.count(&caller))
            {
                continue;
            }

            for (auto &instruction : llvm::instructions(caller))
            {
                if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
                {
                    if (auto callee = calleeOf(call); callee && cycle.count(callee))
                    {
                        entries[callee].push_back(call);
                    }
                }
            }
        }

        for (auto &[member, calls] : entries)
        {
            llvm::ValueToValueMapTy map;
            auto copy = llvm::CloneFunction(member, map);
            copy->setName(member->getName() + ".gpu.stack");
            copy->setLinkage(llvm::GlobalValue::InternalLinkage);

            // the cycle's other functions inlined, until it calls only itself (the cycle's own, here `member`)
            auto onlyItself = false;
            for (auto round = 0; round < 8 && !onlyItself; round++)
            {
                llvm::SmallVector<llvm::CallBase *> others;
                for (auto &instruction : llvm::instructions(*copy))
                    if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
                        if (auto callee = calleeOf(call); callee && callee != member && cycle.count(callee))
                            others.push_back(call);

                onlyItself = others.empty();
                for (auto call : others)
                {
                    llvm::InlineFunctionInfo info;
                    if (!llvm::InlineFunction(*call, info).isSuccess())
                    {
                        round = 8;
                        break;
                    }
                }
            }

            if (!onlyItself)
            {
                copy->eraseFromParent();
                keepsGpuCalls(member, "the functions that call each other with it do not come to one that calls "
                                      "only itself");
                continue;
            }

            for (auto &instruction : llvm::instructions(*copy))
                if (auto call = llvm::dyn_cast<llvm::CallInst>(&instruction))
                    if (call->getCalledOperand() == member)
                        call->setCalledOperand(copy);

            if (!stackRecursion(*copy))
            {
                copy->eraseFromParent();
                keepsGpuCalls(member, "its shape is not one made a loop (a slot of a size known only as it runs, "
                                      "or a call of itself through a pointer)");
                continue;
            }

            for (auto call : calls)
            {
                call->setCalledOperand(copy);
            }

            if (llvm::verifyFunction(*copy, &messages))
            {
                return makeError("the GPU's loop of '" + member->getName() + "', a function that calls itself, is "
                                 "not valid (tslang's fault)");
            }
        }
    }

    return llvm::Error::success();
}

llvm::Expected<std::unique_ptr<llvm::Module>> prepareDeviceModule(llvm::Module &hostModule,
                                                                  const std::set<std::string> &kernelNames,
                                                                  const GpuArrayFields &arrayFields, bool refCounted,
                                                                  bool owned, llvm::raw_ostream &messages)
{
    auto device = llvm::CloneModule(hostModule);
    // (a number of 2^63 or more made an integer, #2532: a call in the host's module until its optimizer is done;
    // a kernel has the arithmetic itself)
    ts::NumberWrapPass::writeOut(*device);

    // nothing of the host's: its constructors, what it keeps alive, its debug info, its comdats
    for (auto name : {"llvm.global_ctors", "llvm.global_dtors", "llvm.used", "llvm.compiler.used"})
    {
        if (auto global = device->getGlobalVariable(name))
        {
            global->eraseFromParent();
        }
    }

    llvm::StripDebugInfo(*device);

    // nor what a print in a kernel does: its call becomes a record (recordPrints), and the CPU prints. Before anything
    // looks at what the kernels reach: an array's text is made by functions that call themselves, and with them
    // inlined into the kernel (unrollKernelRecursion) no call was left to record (#2456)
    for (auto &site : printSites(*device))
    {
        site.first->deleteBody();
        site.first->setComdat(nullptr);
    }

    // nor the host's linker options (obj.cpp's includeUncaughtReporter gives a COFF entry one string each; the ELF
    // writer of an AMDGPU object wants two and stopped every --emit=exe of a GPU program, TSLANG_ISSUES 271)
    if (auto *linkerOptions = device->getNamedMetadata("llvm.linker.options"))
    {
        device->eraseNamedMetadata(linkerOptions);
    }

    // the CPU's check of an element stored at a negative index (MLIRGen's mlirGenArrayIndexCheck), which throws or
    // asserts: neither runs on the GPU, and a kernel's own writes are checked (unsigned) where it stores
    // (and --check-reads' check of an element read)
    for (auto *checkName : {".array_index_check", ARRAY_READ_CHECK_FUNC_NAME})
    {
        auto *indexCheck = device->getFunction(checkName);
        if (!indexCheck)
        {
            continue;
        }

        for (auto *user : llvm::make_early_inc_range(indexCheck->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call || call->getCalledFunction() != indexCheck)
            {
                continue;
            }

            // (an invoke under -mm=rc, whose cleanup gives counts back: on to where it returns)
            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                llvm::BranchInst::Create(invoke->getNormalDest(), invoke->getIterator());
                invoke->getUnwindDest()->removePredecessor(invoke->getParent());
            }

            call->eraseFromParent();
        }

        if (indexCheck->use_empty())
        {
            indexCheck->eraseFromParent();
        }
    }

    // the check of a field that a test narrowed, read after a call (MLIRGen's checkStillNarrowed), throws on the CPU. The
    // GPU throws nothing: a value of another type is a trap there, as a write past an array's end is
    if (auto narrowedCheck = device->getFunction(".narrowed_check"); narrowedCheck && !narrowedCheck->isDeclaration())
    {
        for (auto *user : llvm::make_early_inc_range(narrowedCheck->users()))
        {
            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(user); invoke && invoke->getCalledFunction() == narrowedCheck)
            {
                llvm::changeToCall(invoke);
            }
        }

        narrowedCheck->deleteBody();
        narrowedCheck->setLinkage(llvm::GlobalValue::InternalLinkage);
        narrowedCheck->setDoesNotThrow();
        auto &context = narrowedCheck->getContext();
        auto *entry = llvm::BasicBlock::Create(context, "", narrowedCheck);
        auto *isAnother = llvm::BasicBlock::Create(context, "", narrowedCheck);
        auto *holds = llvm::BasicBlock::Create(context, "", narrowedCheck);
        llvm::IRBuilder<> builder(entry);
        builder.CreateCondBr(narrowedCheck->getArg(0), holds, isAnother);
        builder.SetInsertPoint(isAnother);
        builder.CreateIntrinsic(llvm::Intrinsic::trap, {});
        builder.CreateBr(holds);
        builder.SetInsertPoint(holds);
        builder.CreateRetVoid();
    }

    // -mm=rc on the GPU (stripCounts): before the calls are devirtualized, after, and before the kernel subset is
    // checked (a release a resolved, inlined or unrolled call reaches)
    auto stripCounts = [&]() {
        if (!refCounted)
        {
            return;
        }

        // -mm=rc's counts (OwnershipRoutineLogic's retain and release routines, tsret_/tsrel_ and their kinds): none on
        // the GPU. A kernel's arrays and objects are the host's, held by it for the launch, or its own (gpuLocal,
        // gpuShared, objects on its threads' stacks), and their copies there have no count word: what a kernel retains
        // it releases, and nothing it has is freed there
        for (auto &function : llvm::make_early_inc_range(*device))
        {
            auto name = function.getName();
            auto counting = name.starts_with("tsret") || name.starts_with("tsrel") || name.starts_with("tsoret") ||
                            name.starts_with("tsshr") || name == "__tslang_retain_block_slot" ||
                            name == "__tslang_free_block" || name == "__tslang_free_string";
            if (!counting || !function.getReturnType()->isVoidTy())
            {
                continue;
            }


            for (auto *user : llvm::make_early_inc_range(function.users()))
            {
                auto call = llvm::dyn_cast<llvm::CallBase>(user);
                if (!call || call->getCalledOperand() != &function)
                {
                    continue;
                }

                if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
                {
                    llvm::BranchInst::Create(invoke->getNormalDest(), invoke->getIterator());
                    invoke->getUnwindDest()->removePredecessor(invoke->getParent());
                }

                call->eraseFromParent();
            }

            // what is left is data: a type's descriptor (its release, retain and share routines, for the CPU): null
            // there, so that what the GPU has reaches none of them
            auto onlyData = true;
            for (auto *user : function.users())
            {
                onlyData &= llvm::isa<llvm::Constant>(user);
            }

            if (onlyData && !function.use_empty())
            {
                function.replaceAllUsesWith(llvm::ConstantPointerNull::get(function.getType()));
            }
        }

        // and a call -mm=rc gives an exception's way that only cleans up (a landing pad with no `catch`: a method
        // called through its object, its count given back on the way out) is a call: nothing is thrown on the GPU. A
        // kernel's own try/catch keeps its `catch`, and is refused below as under gc
        for (auto &function : *device)
        {
            if (function.isDeclaration())
            {
                continue;
            }

            for (auto &instruction : llvm::make_early_inc_range(llvm::instructions(function)))
            {
                auto invoke = llvm::dyn_cast<llvm::InvokeInst>(&instruction);
                if (!invoke)
                {
                    continue;
                }

                auto pad = invoke->getLandingPadInst();
                auto catches = false;
                for (unsigned clause = 0; pad && clause < pad->getNumClauses(); clause++)
                {
                    catches |= pad->isCatch(clause);
                }

                if (pad && !catches)
                {
                    llvm::changeToCall(invoke);
                }
            }

            // Itanium's (Linux) marks of a try's entry and its pads (ts.internal.eh_try / _pad, read by the host's
            // ItaniumEndCatchPass): nothing on the GPU, whose cleanup-only ways are calls above (a kernel's own
            // `catch` is refused below, as on Windows)
            for (auto &instruction : llvm::make_early_inc_range(llvm::instructions(function)))
            {
                auto call = llvm::dyn_cast<llvm::CallInst>(&instruction);
                auto callee = call ? call->getCalledFunction() : nullptr;
                if (callee &&
                    (callee->getName() == "ts.internal.eh_try" || callee->getName() == "ts.internal.eh_try_pad"))
                {
                    call->eraseFromParent();
                }
            }

            llvm::removeUnreachableBlocks(function);
        }
    };
    stripCounts();

    // a method a subclass overrides: called as the object's class has it, the class chosen by the object's vtable
    devirtualizeCalls(*device, hostModule, kernelNames, arrayFields);
    stripCounts();

    // a function that calls itself and makes objects (calls Math.random, reads the program's variables): its copies
    // inlined, a depth deep
    if (auto error = unrollKernelRecursion(*device, kernelNames))
    {
        return std::move(error);
    }

    // the other functions that call themselves (of numbers): each a loop over a stack of its own
    // (TSLANG_GPU_STACK=0: the GPU's own calls, as before)
    if (auto stackOff = llvm::sys::Process::GetEnv("TSLANG_GPU_STACK"); !(stackOff && *stackOff == "0"))
    {
        if (auto error = stackKernelRecursion(*device, kernelNames, messages))
        {
            return std::move(error);
        }
    }

    // a kernel that waits at gpuBarrier: its array accesses guarded, as it runs past n
    guardBarrierKernels(*device, kernelNames);

    // the other kernels: a write past an array's end is not made, and recorded for the runtime to report
    recordKernelFaults(*device, kernelNames);
    if (auto tooDeep = device->getFunction(RECURSION_STUB))
    {
        // a kernel the faults are not recorded for (one that waits at gpuBarrier): the copies' end could not say so
        if (!tooDeep->use_empty())
        {
            auto kernel = llvm::cast<llvm::Instruction>(*tooDeep->user_begin())->getFunction()->getName();
            return makeError("the kernel '" + kernel + "' waits at gpuBarrier and calls a function that calls itself "
                             "(on the way to objects it makes, Math.random or the program's variables) to a depth "
                             "its arguments do not count from a constant: such a kernel's copies of it must end by "
                             "themselves");
        }

        tooDeep->eraseFromParent();
    }

    // (every call of it is recorded: no kernel that waits at gpuBarrier reaches a loop of stackKernelRecursion)
    if (auto stackFull = device->getFunction(STACK_STUB); stackFull && stackFull->use_empty())
    {
        stackFull->eraseFromParent();
    }

    // print in a kernel: records for the runtime to replay on the CPU
    recordPrints(*device);

    // a write past an array's end that is left (not recognized above) grows it on the CPU (the heap): on the GPU
    // it traps
    llvm::SmallVector<llvm::CallInst *> growCalls;
    for (auto &function : *device)
    {
        for (auto &inst : llvm::instructions(function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallInst>(&inst))
            {
                if (auto callee = call->getCalledFunction(); callee && (callee->getName().starts_with(".array_grow.") || callee->getName() == "__tslang_gpu_past_end"))
                {
                    growCalls.push_back(call);
                }
            }
        }
    }

    for (auto call : growCalls)
    {
        llvm::IRBuilder<> builder(call);
        builder.CreateIntrinsic(llvm::Intrinsic::trap, {});
        call->eraseFromParent();
    }

    inlineMathFunctions(*device);
    if (auto linked = linkMathLibrary(*device))
    {
        return std::move(linked);
    }

    if (auto linked = linkMatMulLibrary(*device))
    {
        return std::move(linked);
    }

    // no lifetime markers: they have to be on an alloca itself, and on AMD (whose stack is address space 5) and
    // Intel (generic pointers) a local moves and is seen through a cast (the Math library's arrays have them)
    eraseLifetimeMarkers(*device);

    for (auto &kernelName : kernelNames)
    {
        auto kernel = device->getFunction(kernelName);
        if (!kernel || kernel->isDeclaration())
        {
            return makeError("the kernel '" + kernelName + "' has no body in this module");
        }
    }

    // everything but the kernels internal (what they do not reach goes), and nothing of the host's ABI
    for (auto &function : *device)
    {
        if (!function.isDeclaration())
        {
            function.setLinkage(kernelNames.count(function.getName().str()) ? llvm::GlobalValue::ExternalLinkage
                                                                            : llvm::GlobalValue::InternalLinkage);
        }

        function.setComdat(nullptr);
        function.setDLLStorageClass(llvm::GlobalValue::DefaultStorageClass);
        function.setPersonalityFn(nullptr);
        function.removeFnAttr("target-cpu");
        function.removeFnAttr("target-features");
        function.removeFnAttr("tune-cpu");
        function.removeFnAttr(llvm::Attribute::UWTable);
    }

    for (auto &global : device->globals())
    {
        // the fault record stays the module's own, for the runtime to find by name
        if (!global.isDeclaration() && global.getName() != FAULT_GLOBAL && global.getName() != PRINT_GLOBAL &&
            global.getName() != VTABLES_GLOBAL)
        {
            global.setLinkage(llvm::GlobalValue::InternalLinkage);
        }

        global.setComdat(nullptr);
        global.setDLLStorageClass(llvm::GlobalValue::DefaultStorageClass);
        global.setSection("");
    }

    for (auto &alias : llvm::make_early_inc_range(device->aliases()))
    {
        alias.replaceAllUsesWith(alias.getAliasee());
        alias.eraseFromParent();
    }

    device->getComdatSymbolTable().clear();

    llvm::ModuleAnalysisManager dceAnalyses;
    llvm::GlobalDCEPass().run(*device, dceAnalyses);

    // objects a kernel makes: on its threads' stacks
    if (auto error = lowerKernelObjects(*device, kernelNames))
    {
        return std::move(error);
    }

    // what nothing uses goes, and with it what only it reached (a union of objects' type descriptors, whose release
    // functions are the CPU heap's)
    for (auto &function : *device)
    {
        for (auto changed = !function.isDeclaration(); changed;)
        {
            changed = false;
            for (auto &instruction : llvm::make_early_inc_range(llvm::instructions(function)))
            {
                if (llvm::isInstructionTriviallyDead(&instruction))
                {
                    instruction.eraseFromParent();
                    changed = true;
                }
            }
        }
    }

    llvm::ModuleAnalysisManager objectsDceAnalyses;
    llvm::GlobalDCEPass().run(*device, objectsDceAnalyses);

    // memcmp: a class's `.instanceOf` compares names with it (`s instanceof Square`), and `==` of strings (print's
    // literal text, `"a" == s`); strcmp: `<` of them. The strings a kernel has are the module's constants, which the
    // GPU has too, with their lengths before them: the GPU's own, a loop over bytes
    if (auto strcmpFunction = device->getFunction("strcmp");
        strcmpFunction && strcmpFunction->isDeclaration() && !strcmpFunction->use_empty())
    {
        defineDeviceStrcmp(*strcmpFunction);
    }

    for (auto name : {"memcmp", "bcmp"})
    {
        if (auto compare = device->getFunction(name); compare && compare->isDeclaration() && !compare->use_empty())
        {
            defineDeviceMemcmp(*compare);
        }
    }

    // what the steps since made (inlined, unrolled, resolved) counts nothing either
    stripCounts();
    llvm::ModuleAnalysisManager countsDceAnalyses;
    llvm::GlobalDCEPass().run(*device, countsDceAnalyses);

    // a kernel may store a reference into an object the launch gave it (`a[i].next = a[0]`, or null). The GPU has no
    // counts; the copy back sees each field that holds another object than before (GpuRuntime.c's gpuRelinkNote, with
    // the classes the program gives it before the launch: MLIRGenImpl::mlirGenGpuClassTypes). -mm=rc counts it;
    // -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md, R1 as revised) checks each object still has one
    // owner, and frees what no field holds any longer (gpuRelinksOwn). Own's release of a field's old value in the
    // kernel is stripped above: the copy back is where it goes.

    // the kernel subset: what is left to call is the GPU's own (llvm.* intrinsics, the block's builtins), or it is
    // refused
    for (auto &function : *device)
    {
        if (function.isDeclaration() && !function.isIntrinsic() && !function.use_empty() &&
            !isBlockBuiltin(function.getName()) && function.getName() != RANDOM_FUNCTION)
        {
            return makeError(describeUnsupportedCall(*device, function, kernelNames));
        }
    }

    for (auto &global : device->globals())
    {
        if (global.isDeclaration() && !global.use_empty())
        {
            return makeError("a kernel reads '" + global.getName() + "', which is not on the GPU");
        }

        // a class's name (`.instanceOf` compares it): set when compiling, never written, a constant
        if (global.getName().ends_with("..rtti") && global.hasInitializer())
        {
            global.setConstant(true);
        }

        // a variable of the program is set when it runs (its initializer is the startup code's, which the GPU
        // does not run): on the GPU it would stay as it was compiled, and reading it as the program sees it
        // would be wrong, silently. Only constants (literal text, tables) go to the GPU (and the GPU's own: the fault
        // record, the dummy object of skippedRead).
        // A number, an integer, a float or a boolean that kernels only read is passed to each launch (its value
        // then: isKernelVariable).
        if (!global.isConstant() && !global.use_empty() && isKernelVariableName(global.getName()) &&
            !isKernelVariable(global))
        {
            for (auto user : global.users())
            {
                if (llvm::isa<llvm::StoreInst>(user) || llvm::isa<llvm::AtomicRMWInst>(user) ||
                    llvm::isa<llvm::AtomicCmpXchgInst>(user))
                {
                    return makeError("a kernel writes the program's variable '" + global.getName() +
                                     "', which the GPU does not share: return it, or write it to an array");
                }
            }

            return makeError("a kernel reads the program's variable '" + global.getName() +
                             "', which the GPU does not share: a number, an integer, a float or a boolean goes to "
                             "the GPU with each launch, other values have to be passed to the kernel as arguments");
        }
    }

    return std::move(device);
}

// An OpenCL sub-group function of Intel's GPUs: convergent, so that nothing moves it to where fewer of the
// sub-group's work items reach it
llvm::Value *subGroupCall(llvm::IRBuilder<> &builder, llvm::StringRef name, llvm::Type *result,
                          llvm::ArrayRef<llvm::Value *> args)
{
    auto call = llvm::cast<llvm::CallInst>(openClCall(builder, name, result, args));
    call->getCalledFunction()->addFnAttr(llvm::Attribute::Convergent);
    call->addFnAttr(llvm::Attribute::Convergent);
    return call;
}

// the thread's lane in its warp (an i32)
llvm::Value *warpLane(llvm::IRBuilder<> &builder, const GpuTarget &target)
{
    if (target.intel())
    {
        return subGroupCall(builder, "_Z22get_sub_group_local_idv", builder.getInt32Ty(), {});
    }

    if (target.amd())
    {
        // HIP's __lane_id(): the lanes below this one, of all of them
        auto all = builder.getInt32(-1);
        auto low = builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_mbcnt_lo, {all, builder.getInt32(0)});
        return builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_mbcnt_hi, {all, low});
    }

    return builder.CreateIntrinsic(llvm::Intrinsic::nvvm_read_ptx_sreg_laneid, {});
}

// the warp's size (an i32): NVIDIA's 32, AMD's wavefront (32 on the GPUs from gfx10 on, 64 before), Intel's
// sub-group, which its driver picks per kernel (8, 16 or 32; the block's last can be smaller)
llvm::Value *warpSize(llvm::IRBuilder<> &builder, const GpuTarget &target, unsigned waveSize)
{
    if (target.intel())
    {
        return subGroupCall(builder, "_Z18get_sub_group_sizev", builder.getInt32Ty(), {});
    }

    return builder.getInt32(target.amd() ? waveSize : 32);
}

// the 32 bits of `value` of the warp's lane `source` (an i32 below the warp's size)
llvm::Value *shuffle32(llvm::IRBuilder<> &builder, const GpuTarget &target, llvm::Value *value, llvm::Value *source)
{
    if (target.intel())
    {
        // SPV_INTEL_subgroups' OpSubgroupShuffleINTEL
        return subGroupCall(builder, "_Z23intel_sub_group_shufflejj", builder.getInt32Ty(), {value, source});
    }

    if (target.amd())
    {
        // the lanes' values by address, 4 bytes a lane
        return builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_ds_bpermute,
                                       {builder.CreateShl(source, 2), value});
    }

    // of the lanes that run here, as CUDA's __shfl_sync(__activemask(), ...)
    auto mask = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_activemask, {});
    return builder.CreateIntrinsic(llvm::Intrinsic::nvvm_shfl_sync_idx_i32,
                                   {mask, value, source, builder.getInt32(0x1f)});
}

// a number (4 or 8 bytes: an int, float, number, a 64-bit integer) of the warp's lane `source`
llvm::Value *shuffleValue(llvm::IRBuilder<> &builder, const GpuTarget &target, llvm::Value *value, llvm::Value *source)
{
    auto type = value->getType();
    auto bits = type->getPrimitiveSizeInBits().getFixedValue();
    auto i32 = builder.getInt32Ty();
    if (bits == 32)
    {
        return builder.CreateBitCast(shuffle32(builder, target, builder.CreateBitCast(value, i32), source), type);
    }

    // 64 bits: each half
    auto i64 = builder.getInt64Ty();
    auto whole = builder.CreateBitCast(value, i64);
    auto low = shuffle32(builder, target, builder.CreateTrunc(whole, i32), source);
    auto high = shuffle32(builder, target, builder.CreateTrunc(builder.CreateLShr(whole, 32), i32), source);
    auto joined = builder.CreateOr(builder.CreateZExt(low, i64), builder.CreateShl(builder.CreateZExt(high, i64), 32));
    return builder.CreateBitCast(joined, type);
}

// the lanes for which `predicate` is true, a bit each (lane 0 the lowest), of the warp's lanes that run here
llvm::Value *warpBallot(llvm::IRBuilder<> &builder, const GpuTarget &target, llvm::Value *predicate, unsigned waveSize)
{
    if (target.intel())
    {
        // the sub-group's sum of each work item's own bit (SPIR-V 1.2 has no ballot without an extension)
        auto bit = builder.CreateShl(builder.CreateZExt(predicate, builder.getInt32Ty()), warpLane(builder, target));
        return subGroupCall(builder, "_Z20sub_group_reduce_addj", builder.getInt32Ty(), {bit});
    }

    if (target.amd())
    {
        auto waveType = builder.getIntNTy(waveSize);
        return builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_ballot, {waveType}, {predicate});
    }

    auto mask = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_activemask, {});
    return builder.CreateIntrinsic(llvm::Intrinsic::nvvm_vote_ballot_sync, {mask, predicate});
}

// whether `predicate` is true for all (or any) of the warp's lanes that run here
llvm::Value *warpVote(llvm::IRBuilder<> &builder, const GpuTarget &target, llvm::Value *predicate, bool all,
                      unsigned waveSize)
{
    if (target.intel())
    {
        auto vote = subGroupCall(builder, all ? "_Z13sub_group_alli" : "_Z13sub_group_anyi", builder.getInt32Ty(),
                                 {builder.CreateZExt(predicate, builder.getInt32Ty())});
        return builder.CreateIsNotNull(vote);
    }

    if (target.amd())
    {
        auto ballot = warpBallot(builder, target, predicate, waveSize);
        // all: the lanes it is true for are the lanes that run here (exec, the ballot of true)
        return all ? builder.CreateICmpEQ(ballot, warpBallot(builder, target, builder.getTrue(), waveSize))
                   : builder.CreateIsNotNull(ballot);
    }

    auto mask = builder.CreateIntrinsic(llvm::Intrinsic::nvvm_activemask, {});
    return builder.CreateIntrinsic(all ? llvm::Intrinsic::nvvm_vote_all_sync : llvm::Intrinsic::nvvm_vote_any_sync,
                                   {mask, predicate});
}

// The block's builtins as the GPU has them: its thread and block ids, its barrier, and for each gpuShared stub an
// array in the block's shared memory (address space 3 on every GPU here), whose header is a local of the function
// that asks for it. After the address-space work, so that what is made here stays where it is put.
// every thread of the block waits here, and what each wrote before (to shared memory or the GPU's) is seen by all
// of them after: CUDA's __syncthreads
void blockBarrier(llvm::IRBuilder<> &builder, const GpuTarget &target)
{
    auto &context = builder.getContext();
    if (target.intel())
    {
        // barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
        openClCall(builder, "_Z7barrierj", llvm::Type::getVoidTy(context), {builder.getInt32(3)});
    }
    else if (target.amd())
    {
        // as HIP's __syncthreads: the workgroup's memory fenced around the barrier
        auto workgroup = context.getOrInsertSyncScopeID("workgroup");
        builder.CreateFence(llvm::AtomicOrdering::Release, workgroup);
        builder.CreateIntrinsic(llvm::Intrinsic::amdgcn_s_barrier, {});
        builder.CreateFence(llvm::AtomicOrdering::Acquire, workgroup);
    }
    else
    {
        builder.CreateIntrinsic(llvm::Intrinsic::nvvm_barrier_cta_sync_all, {builder.getInt32(0)});
    }
}

llvm::Error lowerBlockBuiltins(llvm::Module &device, const GpuTarget &target, unsigned waveSize)
{
    auto &context = device.getContext();
    auto i64 = llvm::Type::getInt64Ty(context);

    // gpuBlockSize() is a constant in a function the kernels that reach it have blocks of one size for (it is
    // every function, but one two kernels of different blocks share: that asks the GPU)
    std::map<llvm::Function *, std::optional<BlockShape>> functionBlocks;
    for (auto &kernel : device)
    {
        if (kernel.isDeclaration() || !kernel.hasFnAttribute(KERNEL_ATTR))
        {
            continue;
        }

        auto shape = kernelBlock(&kernel);
        for (auto function : reachedFrom({&kernel}))
        {
            auto [found, inserted] = functionBlocks.try_emplace(function, shape);
            if (!inserted && found->second && !(*found->second == shape))
            {
                found->second.reset();
            }
        }
    }

    std::map<std::string, llvm::GlobalVariable *> sharedArrays;
    llvm::SmallVector<llvm::Function *> stubs;
    for (auto &function : device)
    {
        if (function.isDeclaration() && isBlockBuiltin(function.getName()))
        {
            stubs.push_back(&function);
        }
    }

    for (auto stub : stubs)
    {
        auto name = stub->getName();
        for (auto user : llvm::make_early_inc_range(stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call)
            {
                continue;
            }

            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                call = llvm::changeToCall(invoke);
            }

            llvm::IRBuilder<> builder(call);
            llvm::Value *result = nullptr;
            auto [builtin, dimension] = blockBuiltinOf(name);
            if (builtin == THREAD_INDEX_STUB)
            {
                result = blockValue(builder, target, BlockValue::Thread, dimension);
            }
            else if (builtin == BLOCK_INDEX_STUB)
            {
                result = blockValue(builder, target, BlockValue::Block, dimension);
            }
            else if (builtin == BLOCK_SIZE_STUB)
            {
                auto found = functionBlocks.find(call->getFunction());
                result = found != functionBlocks.end() && found->second
                             ? static_cast<llvm::Value *>(builder.getInt32(found->second->size[dimension]))
                             : blockValue(builder, target, BlockValue::Size, dimension);
            }
            else if (name == BARRIER_STUB)
            {
                blockBarrier(builder, target);
            }
            else if (name == FAULT_THREAD_STUB)
            {
                // the thread's x among all the launch's threads
                result = builder.CreateAdd(builder.CreateMul(blockValue(builder, target, BlockValue::Block, 0),
                                                             blockValue(builder, target, BlockValue::Size, 0)),
                                           blockValue(builder, target, BlockValue::Thread, 0));
            }
            else if (name == WARP_LANE_STUB)
            {
                result = warpLane(builder, target);
            }
            else if (name == WARP_SIZE_STUB)
            {
                result = warpSize(builder, target, waveSize);
            }
            else if (name == WARP_BALLOT_STUB)
            {
                if (target.amd() && waveSize > 32)
                {
                    return makeError("gpuBallot() is a mask of 32 lanes, and " + target.arch +
                                     "'s wavefronts have 64 (an AMD GPU from gfx10 on has 32)");
                }

                result = warpBallot(builder, target, call->getArgOperand(0), waveSize);
            }
            else if (name == WARP_ALL_STUB || name == WARP_ANY_STUB)
            {
                result = warpVote(builder, target, call->getArgOperand(0), name == WARP_ALL_STUB, waveSize);
            }
            else if (name.starts_with(WARP_SHUFFLE_PREFIX))
            {
                // the lane to read: gpuShuffle(v, lane) the lane modulo the warp's size, as CUDA's __shfl_sync;
                // gpuShuffleDown(v, d) lane + d, gpuShuffleUp(v, d) lane - d and gpuShuffleXor(v, m) lane ^ m, a
                // thread's own beyond the warp (lane - d below 0 is a large unsigned, so beyond it too)
                auto value = call->getArgOperand(0);
                auto argument = builder.CreateZExtOrTrunc(call->getArgOperand(1), builder.getInt32Ty());
                auto size = warpSize(builder, target, waveSize);
                llvm::Value *source;
                if (name.starts_with(WARP_SHUFFLE_PREFIX "idx"))
                {
                    source = builder.CreateURem(argument, size);
                }
                else
                {
                    auto lane = warpLane(builder, target);
                    auto wanted = name.starts_with(WARP_SHUFFLE_PREFIX "down") ? builder.CreateAdd(lane, argument)
                                  : name.starts_with(WARP_SHUFFLE_PREFIX "up") ? builder.CreateSub(lane, argument)
                                                                               : builder.CreateXor(lane, argument);
                    source = builder.CreateSelect(builder.CreateICmpULT(wanted, size), wanted, lane);
                }

                result = shuffleValue(builder, target, value, source);
            }
            else if (name == IS_SHARED_STUB)
            {
                auto pointer = call->getArgOperand(0);
                if (target.intel())
                {
                    // OpenCL's to_local(p): p in the work-group's memory, or null
                    auto local = openClCall(builder, "_Z8to_localPv", llvm::PointerType::get(context, 3), {pointer});
                    result = builder.CreateIsNotNull(local);
                }
                else
                {
                    llvm::Intrinsic::ID isShared = target.amd() ? (llvm::Intrinsic::ID)llvm::Intrinsic::amdgcn_is_shared
                                                                : (llvm::Intrinsic::ID)llvm::Intrinsic::nvvm_isspacep_shared;
                    result = builder.CreateIntrinsic(isShared, {pointer});
                }
            }
            else
            {
                // __tslang_gpu_shared|<place>|<element size>|<count>
                llvm::SmallVector<llvm::StringRef> parts;
                name.split(parts, '|');
                uint64_t elementSize = 0, count = 0;
                parts[2].getAsInteger(10, elementSize);
                parts[3].getAsInteger(10, count);
                auto &shared = sharedArrays[name.str()];
                if (!shared)
                {
                    auto arrayType = llvm::ArrayType::get(llvm::Type::getIntNTy(context, (unsigned)elementSize * 8), count);
                    shared = new llvm::GlobalVariable(device, arrayType, false, llvm::GlobalValue::InternalLinkage,
                                                      llvm::UndefValue::get(arrayType), "__gpu_shared_" + parts[1], nullptr,
                                                      llvm::GlobalValue::NotThreadLocal, 3);
                    // (16: gpuMatMul's staged tiles read it in vectors of 16 bytes)
                    shared->setAlignment(llvm::Align(16));
                }

                // the array's header { data, length, capacity }, a local of the function, in the generic address
                // space the function's pointers are in
                auto headerPointerType = llvm::cast<llvm::PointerType>(call->getType());
                auto dataType = llvm::PointerType::get(context, headerPointerType->getAddressSpace());
                auto headerType = llvm::StructType::get(context, {dataType, i64, i64});
                auto function = call->getFunction();
                llvm::IRBuilder<> entryBuilder(&*function->getEntryBlock().getFirstInsertionPt());
                llvm::Value *header = entryBuilder.CreateAlloca(headerType, device.getDataLayout().getAllocaAddrSpace(),
                                                                nullptr, ".gpu.shared.header");
                header = builder.CreateAddrSpaceCast(header, headerPointerType);
                builder.CreateStore(builder.CreateAddrSpaceCast(shared, dataType), builder.CreateStructGEP(headerType, header, 0));
                builder.CreateStore(llvm::ConstantInt::get(i64, count), builder.CreateStructGEP(headerType, header, 1));
                builder.CreateStore(llvm::ConstantInt::get(i64, count), builder.CreateStructGEP(headerType, header, 2));
                result = header;
            }

            if (result && !call->getType()->isVoidTy())
            {
                call->replaceAllUsesWith(result->getType() == call->getType()
                                             ? result
                                             : builder.CreateZExtOrTrunc(result, call->getType()));
            }

            call->eraseFromParent();
        }

        stub->eraseFromParent();
    }

    return llvm::Error::success();
}

// SplitMix64's mix of a state
static llvm::Value *splitMix(llvm::IRBuilder<> &builder, llvm::Value *z)
{
    z = builder.CreateMul(builder.CreateXor(z, builder.CreateLShr(z, 30)), builder.getInt64(0xBF58476D1CE4E5B9ull));
    z = builder.CreateMul(builder.CreateXor(z, builder.CreateLShr(z, 27)), builder.getInt64(0x94D049BB133111EBull));
    return builder.CreateXor(z, builder.CreateLShr(z, 31));
}

// a kernel's call in an entry that reaches Math.random, and the kernel's indices there (i, or x, y[, z])
struct RandomCall
{
    llvm::CallInst *call;
    llvm::SmallVector<llvm::Value *, 3> indices;
};

// an entry that takes hidden arguments last: the program's variables its kernel reads, then the launch's seed if
// it calls Math.random
struct HiddenEntry
{
    llvm::Function *entry;
    std::vector<std::string> variables;
    bool random;
};

// whether a function calls Math.random (random) or reads one of the variables, itself or through what it calls
bool reachesHidden(llvm::Function *function, bool random, const std::set<llvm::GlobalVariable *> &variables)
{
    // (reachedFrom leaves out declarations, which Math.random is)
    if (random && reachesRandom(function))
    {
        return true;
    }

    for (auto reached : reachedFrom({function}))
    {
        if (!variables.empty())
        {
            for (auto &instruction : llvm::instructions(*reached))
            {
                if (auto load = llvm::dyn_cast<llvm::LoadInst>(&instruction))
                {
                    if (auto global =
                            llvm::dyn_cast<llvm::GlobalVariable>(load->getPointerOperand()->stripPointerCasts());
                        global && variables.count(global))
                    {
                        return true;
                    }
                }
            }
        }
    }

    return false;
}

// Math.random() in the kernels (RANDOM_FUNCTION above): the functions on the way to it inlined into each entry that
// reaches it, and each call there a step of the state, which each call of the kernel starts from the launch's seed
// (the entry's last argument) and the kernel's indices: index i's numbers are the same whatever the block shape,
// the threads of a reduce, or the GPU
// The program's variables a kernel reads (isKernelVariable) the same way: the functions on the way inlined, and
// each read the entry's argument for it.
llvm::Error lowerHidden(llvm::Module &device, llvm::ArrayRef<HiddenEntry> hiddenEntries,
                        llvm::ArrayRef<RandomCall> kernelCalls, const GpuTarget &target)
{
    if (hiddenEntries.empty())
    {
        return llvm::Error::success();
    }

    auto random = device.getFunction(RANDOM_FUNCTION);
    llvm::SmallVector<llvm::Function *> entries;
    for (auto &hidden : hiddenEntries)
    {
        if (hidden.random)
        {
            entries.push_back(hidden.entry);
        }
    }

    constexpr uint64_t golden = 0x9E3779B97F4A7C15ull;
    auto i64 = llvm::Type::getInt64Ty(device.getContext());
    // each entry's state, set before each call of the kernel: all of them before any is inlined (below), which
    // erases the calls
    llvm::DenseMap<llvm::Function *, llvm::AllocaInst *> states;
    for (auto entry : entries)
    {
        llvm::IRBuilder<> builder(&*entry->getEntryBlock().getFirstInsertionPt());
        states[entry] = builder.CreateAlloca(i64, nullptr, "random.state");
    }

    for (auto &kernelCall : kernelCalls)
    {
        auto entry = kernelCall.call->getFunction();
        auto state = states.lookup(entry);
        if (!state)
        {
            continue;
        }

        llvm::IRBuilder<> builder(kernelCall.call);
        llvm::Value *mixed = entry->getArg(entry->arg_size() - 1);
        for (auto index : kernelCall.indices)
        {
            auto place = builder.CreateZExtOrTrunc(index, i64);
            mixed = splitMix(builder, builder.CreateAdd(builder.CreateXor(mixed, place), builder.getInt64(golden)));
        }

        builder.CreateStore(mixed, state);
    }

    for (auto &hidden : hiddenEntries)
    {
        auto entry = hidden.entry;
        auto state = states.lookup(entry);
        llvm::IRBuilder<> builder(entry->getContext());
        std::set<llvm::GlobalVariable *> variables;
        for (auto &name : hidden.variables)
        {
            variables.insert(device.getNamedGlobal(name));
        }

        // the calls on the way, inlined until Math.random is called, and the variables read, by the entry itself
        for (int depth = 0;; depth++)
        {
            llvm::SmallVector<llvm::CallBase *> calls;
            for (auto &instruction : llvm::instructions(*entry))
            {
                if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
                {
                    auto callee = llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts());
                    if (callee && callee != random && !callee->isDeclaration() &&
                        reachesHidden(callee, hidden.random, variables))
                    {
                        calls.push_back(call);
                    }
                }
            }

            if (calls.empty())
            {
                break;
            }

            if (depth == 64)
            {
                auto name = calls.front()->getCalledFunction()->getName();
                if (hidden.random && reachesHidden(calls.front()->getCalledFunction(), true, {}))
                {
                    return makeError("Math.random is called in a kernel through a function that calls itself ('" +
                                     name +
                                     "'): a GPU thread's random numbers go through the functions its kernel calls, "
                                     "inlined");
                }

                return makeError("a kernel reads the program's variable through a function that calls itself ('" +
                                 name +
                                 "'): the variables a kernel reads go to it through the functions it calls, "
                                 "inlined; pass the value as an argument instead");
            }

            for (auto call : calls)
            {
                llvm::InlineFunctionInfo info;
                auto inlined = llvm::InlineFunction(*call, info);
                if (!inlined.isSuccess())
                {
                    return makeError(llvm::Twine("Math.random in a kernel: a call on its way cannot be inlined (") +
                                     inlined.getFailureReason() + ")");
                }
            }
        }


        // the variables' reads: the entry's arguments for them, before the seed
        auto variablesFrom = entry->arg_size() - (hidden.random ? 1 : 0) - hidden.variables.size();
        llvm::SmallVector<llvm::LoadInst *> reads;
        for (auto &instruction : llvm::instructions(*entry))
        {
            if (auto load = llvm::dyn_cast<llvm::LoadInst>(&instruction))
            {
                if (auto global =
                        llvm::dyn_cast<llvm::GlobalVariable>(load->getPointerOperand()->stripPointerCasts());
                    global && variables.count(global))
                {
                    reads.push_back(load);
                }
            }
        }

        for (auto read : reads)
        {
            auto global = llvm::cast<llvm::GlobalVariable>(read->getPointerOperand()->stripPointerCasts());
            auto position = std::find(hidden.variables.begin(), hidden.variables.end(), global->getName().str()) -
                            hidden.variables.begin();
            llvm::Value *value = entry->getArg(variablesFrom + position);
            builder.SetInsertPoint(read);
            if (value->getType() != read->getType())
            {
                // an integer narrower than 32 bits (a boolean too) came as an i32
                value = builder.CreateTrunc(value, read->getType());
            }

            read->replaceAllUsesWith(value);
            read->eraseFromParent();
        }

        if (!hidden.random)
        {
            continue;
        }

        llvm::SmallVector<llvm::CallBase *> calls;
        for (auto &instruction : llvm::instructions(*entry))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction); call && call->getCalledOperand() == random)
            {
                calls.push_back(call);
            }
        }

        for (auto call : calls)
        {
            builder.SetInsertPoint(call);
            auto next = builder.CreateAdd(builder.CreateLoad(i64, state), builder.getInt64(golden));
            builder.CreateStore(next, state);
            // the top 53 bits, as a number in [0, 1)
            auto bits = builder.CreateLShr(splitMix(builder, next), 11);
            auto value = builder.CreateFMul(builder.CreateUIToFP(bits, builder.getDoubleTy()),
                                            llvm::ConstantFP::get(builder.getDoubleTy(), 0x1p-53));
            call->replaceAllUsesWith(builder.CreateFPCast(value, call->getType()));
            call->eraseFromParent();
        }
    }

    // what still calls it is no entry's now (the kernels and the functions inlined into the entries): dropped
    for (bool erased = true; erased;)
    {
        erased = false;
        for (auto &function : llvm::make_early_inc_range(device))
        {
            if (!function.isDeclaration() && function.use_empty() && function.hasLocalLinkage())
            {
                function.eraseFromParent();
                erased = true;
            }
        }
    }

    for (auto &hidden : hiddenEntries)
    {
        for (auto &name : hidden.variables)
        {
            auto global = device.getNamedGlobal(name);
            if (!global)
            {
                continue;
            }

            global->removeDeadConstantUsers();
            for (auto user : global->users())
            {
                // through a cast (Intel's generic pointers), to the instruction
                while (llvm::isa<llvm::ConstantExpr>(user) && !user->use_empty())
                {
                    user = *user->user_begin();
                }

                auto instruction = llvm::dyn_cast<llvm::Instruction>(user);
                return makeError("a kernel reads the program's variable '" + name +
                                 "' through a function value or a function that calls itself ('" +
                                 (instruction ? instruction->getFunction()->getName() : llvm::StringRef("?")) +
                                 "'): pass the value as an argument instead");
            }
        }
    }

    if (!random)
    {
        return llvm::Error::success();
    }

    if (!random->use_empty())
    {
        auto user = llvm::dyn_cast<llvm::Instruction>(*random->user_begin());
        return makeError("Math.random is called in a kernel through a function value or a function that calls "
                         "itself ('" +
                         (user ? user->getFunction()->getName() : llvm::StringRef("?")) + "')");
    }

    random->eraseFromParent();
    return llvm::Error::success();
}

// While it lives, what LLVM reports as an error in `context` (a backend's: a kernel's shared memory over AMD's limit)
// is kept in `errors` instead of going to the context's handler, which everything else still goes to. A device module
// shares the program's context, and its errors are its target's, not the program's (docs/gpu.md, "--gpu-arch")
class TargetErrors
{
public:
    std::string errors;

    explicit TargetErrors(llvm::LLVMContext &context) : context(context)
    {
        auto previous = context.getDiagnosticHandler();
        context.setDiagnosticHandler(std::make_unique<Handler>(errors, std::move(previous)));
    }

    ~TargetErrors()
    {
        auto handler = context.getDiagnosticHandler();
        context.setDiagnosticHandler(std::move(static_cast<Handler *>(handler.get())->previous));
    }

private:
    struct Handler : public llvm::DiagnosticHandler
    {
        std::string &errors;
        std::unique_ptr<llvm::DiagnosticHandler> previous;

        Handler(std::string &errors, std::unique_ptr<llvm::DiagnosticHandler> previous)
            : errors(errors), previous(std::move(previous))
        {
        }

        bool handleDiagnostics(const llvm::DiagnosticInfo &info) override
        {
            if (info.getSeverity() != llvm::DS_Error)
            {
                return previous && previous->handleDiagnostics(info);
            }

            llvm::raw_string_ostream stream(errors);
            llvm::DiagnosticPrinterRawOStream printer(stream);
            stream << (errors.empty() ? "" : "; ");
            info.print(printer);
            return true;
        }
    };

    llvm::LLVMContext &context;
};

// the prepared device module compiled for one GPU
llvm::Expected<std::string> compileForTarget(const llvm::Module &prepared,
                                             const std::map<std::string, std::set<unsigned>> &launchKernels,
                                             const std::set<std::pair<std::string, int>> &reduceKernels,
                                             const GpuTarget &target)
{
    auto device = llvm::CloneModule(prepared);
    TargetErrors diagnosed(device->getContext());
    // the program's variables each kernel reads, found before a GPU's own steps change how they are read (Intel's
    // through generic pointers): the host's kinds were found the same way, on the prepared module
    std::map<std::string, std::vector<std::string>> variablesOf;
    for (auto &[kernelName, dimensionsLaunched] : launchKernels)
    {
        variablesOf[kernelName] = kernelVariables(device->getFunction(kernelName));
    }

    for (auto &[kernelName, op] : reduceKernels)
    {
        variablesOf[kernelName] = kernelVariables(device->getFunction(kernelName));
    }

    // the kernels that wait at gpuBarrier, found while the barrier is still a call
    std::set<std::string> barrierKernelNames;
    for (auto &[kernelName, dimensionsLaunched] : launchKernels)
    {
        if (reachesBarrier(device->getFunction(kernelName)))
        {
            barrierKernelNames.insert(kernelName);
        }
    }

    auto &context = device->getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    // the entries of the kernels that call Math.random, which take the launch's seed last
    llvm::SmallVector<HiddenEntry> hiddenEntries;
    llvm::SmallVector<RandomCall> randomCalls;

    llvm::Triple triple(target.triple());
    std::string error;
    auto llvmTarget = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!llvmTarget)
    {
        return makeError(error);
    }

    llvm::TargetOptions options;
    if (target.intel())
    {
        // gpuShuffle's OpSubgroupShuffleINTEL is SPV_INTEL_subgroups' (Level Zero's drivers have it): the backend
        // takes the extensions it may use from its option only, `-spirv-ext`, so it is given that
        static std::once_flag extensionsSet;
        std::call_once(extensionsSet, [] {
            auto &registered = llvm::cl::getRegisteredOptions();
            if (auto found = registered.find("spirv-ext"); found != registered.end())
            {
                found->second->addOccurrence(0, "spirv-ext", "+SPV_INTEL_subgroups");
            }
        });
    }

    // Intel: the IR is optimized (O3, below) and the driver compiles the SPIR-V for its GPU; the backend's own
    // optimizations moved blocks before the blocks that dominate them, which SPIR-V does not allow (the Math
    // library's loops), so it runs without them
    std::unique_ptr<llvm::TargetMachine> machine(llvmTarget->createTargetMachine(
        triple, target.intel() ? "" : target.arch, "", options,
        target.amd() ? llvm::Reloc::PIC_ : llvm::Reloc::Static, std::nullopt,
        target.intel() ? llvm::CodeGenOptLevel::None : llvm::CodeGenOptLevel::Aggressive));
    if (!machine)
    {
        return makeError("no " + triple.str() + " target machine for '" + target.arch + "'");
    }

    device->setTargetTriple(triple);
    device->setDataLayout(machine->createDataLayout());
    relaxAtomics(*device, target.amd() ? "agent" : "device");
    if (target.amd())
    {
        moveToAmdAddressSpaces(*device);
        // the fault record, as HIP's own device variables are: protected, found by name (hipModuleGetGlobal)
        if (auto fault = device->getGlobalVariable(FAULT_GLOBAL))
        {
            fault->setVisibility(llvm::GlobalValue::ProtectedVisibility);
        }
        // code object v5 (ROCm 5.0 and newer load it), not LLVM's newer default v6, which older ROCm refuses; a
        // family's (gfx11-generic) needs v6
        device->addModuleFlag(llvm::Module::Error, "amdhsa_code_object_version",
                              llvm::StringRef(target.arch).ends_with("-generic") ? 600 : 500);
    }
    else if (target.intel())
    {
        // an 8- or 16-bit atomic (Atomics on a u16[]) needs SPV_INTEL_16bit_atomics, which LLVM's backend stops
        // the compiler for: refused for Intel's GPUs, by name (left out with a warning if Intel is a default)
        for (auto &function : *device)
        {
            for (auto &instruction : llvm::instructions(function))
            {
                llvm::Type *type = nullptr;
                if (auto rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&instruction))
                    type = rmw->getType();
                else if (auto exchange = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&instruction))
                    type = exchange->getCompareOperand()->getType();
                if (type && type->isIntegerTy() && type->getIntegerBitWidth() < 32)
                {
                    return makeError("'" + function.getName() + "' has an atomic on " +
                                     llvm::Twine(type->getIntegerBitWidth()) +
                                     "-bit integers, which Intel's GPUs do not all have: use an int[] array");
                }
            }
        }

        expandFloatAtomics(*device);
        device = toGenericPointers(*device);
    }

    // AMD's wavefront: 32 lanes on the GPUs from gfx10 on (LLVM's default there), 64 before
    unsigned waveSize = 32;
    if (target.amd() && machine->getMCSubtargetInfo().checkFeatures("+wavefrontsize64"))
    {
        waveSize = 64;
    }

    if (auto error = lowerBlockBuiltins(*device, target, waveSize))
    {
        return std::move(error);
    }

    // a kernel's entry is the GPU's kind of function
    // (code: the kernel's own function, which the entry, made empty, is to call)
    auto makeEntry = [&](llvm::Function *entry, unsigned threads, llvm::Function *code) {
        switch (target.kind)
        {
        case GpuTarget::Amd:
            entry->setCallingConv(llvm::CallingConv::AMDGPU_KERNEL);
            // the runtime launches blocks of the kernel's threads (256 unless it says)
            entry->addFnAttr("amdgpu-flat-work-group-size", "1," + std::to_string(threads));
            if (auto waves = kernelCodeAttribute(code, "tslang-amd-waves-per-eu"); !waves.empty())
            {
                entry->addFnAttr("amdgpu-waves-per-eu", waves);
            }
            break;
        case GpuTarget::Intel: {
            entry->setCallingConv(llvm::CallingConv::SPIR_KERNEL);
            // the driver picks a subgroup (warp) of 8, 16 or 32 per kernel, so one kernel's gpuWarpSize() could
            // be another's half (an int kernel 32, a number one 16): each is 16, which every Intel GPU has; but
            // gpuMatMul's tiles (which use no warp builtins) ask for 8
            unsigned subGroup = INTEL_SUBGROUP_SIZE;
            if (auto size = kernelCodeAttribute(code, "tslang-intel-sub-group-size"); !size.empty())
            {
                llvm::StringRef(size).getAsInteger(10, subGroup);
            }

            entry->setMetadata("intel_reqd_sub_group_size",
                               llvm::MDNode::get(context, {llvm::ConstantAsMetadata::get(
                                                              llvm::ConstantInt::get(i32, subGroup))}));
            break;
        }
        default:
            entry->setCallingConv(llvm::CallingConv::PTX_Kernel);
            break;
        }
    };

    // On SPIR-V an array comes in as a pointer to the GPU's memory (1), which an OpenCL kernel's pointer parameter
    // has to be, and the kernel sees it as a generic one
    auto entryParamType = [&](llvm::Type *type) -> llvm::Type * {
        return target.intel() && type->isPointerTy() ? llvm::PointerType::get(context, GenericPointerTypes::globalSpace)
                                                     : type;
    };
    // the kernel's arguments: its indices (i, or x, y and z), then the entry's own arguments
    auto kernelArgs = [&](llvm::IRBuilder<> &builder, llvm::Function *kernel, llvm::ArrayRef<llvm::Value *> indices,
                          llvm::iterator_range<llvm::Function::arg_iterator> entryArgs) {
        llvm::SmallVector<llvm::Value *> callArgs;
        for (auto [position, index] : llvm::enumerate(indices))
        {
            callArgs.push_back(builder.CreateZExtOrTrunc(index, kernel->getArg(position)->getType()));
        }

        for (auto [arg, param] : llvm::zip(entryArgs, llvm::drop_begin(kernel->args(), indices.size())))
        {
            callArgs.push_back(arg.getType() == param.getType()
                                   ? static_cast<llvm::Value *>(&arg)
                                   : builder.CreateAddrSpaceCast(&arg, param.getType()));
        }

        return callArgs;
    };

    // per kernel gpuLaunch runs, its entry: if (i < n) kernel(i, args...); on a grid (i32 n, i32 w, i32 h[, i32 d],
    // args...): if (i < n) kernel(i % w, i / w, args...), and with z, kernel(i % w, (i / w) % h, i / (w * h), ...)
    for (auto &[kernelName, dimensionsLaunched] : launchKernels)
    for (auto dimensions : dimensionsLaunched)
    {
        auto kernel = device->getFunction(kernelName);
        // a barrier kernel's last parameter is the entry's to give: whether the thread is below n
        auto guardedKernel = kernel->hasFnAttribute(ACTIVE_ATTR);
        llvm::SmallVector<llvm::Type *> params{i32};
        if (dimensions > 1)
        {
            params.append(dimensions, i32);
        }

        for (auto &arg : llvm::drop_begin(kernel->args(), dimensions))
        {
            if (guardedKernel && arg.getArgNo() + 1 == kernel->arg_size())
            {
                break;
            }

            params.push_back(entryParamType(arg.getType()));
        }

        auto variables = variablesOf[kernelName];
        for (auto &name : variables)
        {
            params.push_back(kernelVariableParamType(device->getNamedGlobal(name)->getValueType()));
        }

        auto random = reachesRandom(kernel);
        if (random)
        {
            params.push_back(llvm::Type::getInt64Ty(context));
        }

        auto hiddenCount = variables.size() + (random ? 1 : 0);

        auto entryType = llvm::FunctionType::get(llvm::Type::getVoidTy(context), params, false);
        auto entry = llvm::Function::Create(entryType, llvm::GlobalValue::ExternalLinkage,
                                            launchEntryName(kernelName, dimensions), *device);
        if (hiddenCount)
        {
            hiddenEntries.push_back({entry, variables, random});
        }
        auto shape = kernelBlock(kernel);
        makeEntry(entry, shape.threads(), kernel);

        auto entryBlock = llvm::BasicBlock::Create(context, "entry", entry);
        auto runBlock = llvm::BasicBlock::Create(context, "run", entry);
        auto doneBlock = llvm::BasicBlock::Create(context, "done", entry);
        llvm::IRBuilder<> builder(entryBlock);
        // a block of as many dimensions as the grid is a tile of it: x = the block's x * its width + the thread's
        // x, and y (and z) the same; the runtime launches as many blocks as cover the grid in each (GpuRuntime.c)
        auto tiled = dimensions > 1 && shape.dimensions == dimensions;
        llvm::Value *index = nullptr;
        llvm::Value *inside = nullptr;
        llvm::SmallVector<llvm::Value *> indices;
        if (tiled)
        {
            inside = builder.getTrue();
            for (unsigned dimension = 0; dimension < dimensions; dimension++)
            {
                auto coordinate = builder.CreateAdd(
                    builder.CreateMul(blockValue(builder, target, BlockValue::Block, dimension),
                                      builder.getInt32(shape.size[dimension])),
                    blockValue(builder, target, BlockValue::Thread, dimension), dimension == 0 ? "x" : dimension == 1 ? "y" : "z");
                indices.push_back(coordinate);
                inside = builder.CreateAnd(inside, builder.CreateICmpSLT(coordinate, entry->getArg(1 + dimension)));
            }
        }
        else
        {
            index = threadIndex(builder, target);
            inside = builder.CreateICmpSLT(index, entry->getArg(0));
        }

        // a kernel that waits at gpuBarrier runs on every thread of every block, the last block's past n too: a
        // barrier is reached by all the threads of a block, or it waits for ever. Its array accesses are guarded
        // (guardBarrierKernels), by whether the thread's index is below n (inside the grid): its last argument.
        if (barrierKernelNames.count(kernelName))
        {
            builder.CreateBr(runBlock);
        }
        else
        {
            builder.CreateCondBr(inside, runBlock, doneBlock);
        }

        builder.SetInsertPoint(runBlock);
        if (!tiled)
        {
            indices = {index};
        }

        if (dimensions > 1 && !tiled)
        {
            // i is below n = w * h (* d), so not negative: unsigned division
            auto width = entry->getArg(1);
            auto x = builder.CreateURem(index, width, "x");
            auto rest = builder.CreateUDiv(index, width);
            indices = {x, rest};
            if (dimensions == 3)
            {
                auto height = entry->getArg(2);
                indices = {x, builder.CreateURem(rest, height, "y"), builder.CreateUDiv(rest, height, "z")};
            }
        }

        auto args = kernelArgs(builder, kernel, indices,
                               llvm::drop_end(llvm::drop_begin(entry->args(), dimensions == 1 ? 1 : 1 + dimensions),
                                              hiddenCount));
        if (guardedKernel)
        {
            args.push_back(inside);
        }

        auto call = builder.CreateCall(kernel, args);
        call->setCallingConv(kernel->getCallingConv());
        if (random)
        {
            randomCalls.push_back({call, llvm::SmallVector<llvm::Value *, 3>(indices.begin(), indices.end())});
        }
        builder.CreateBr(doneBlock);

        builder.SetInsertPoint(doneBlock);
        builder.CreateRetVoid();
    }

    // per kernel gpuReduce adds up, its entry: (i32 threads, sums, i32 n, args...). Thread t adds up kernel(i, args...)
    // for i = t, t + threads, ... below n, in a sum of its own; a block's 256 sums are then added up in shared memory,
    // always in the same pairs (a tree: slot l and l + 128, then l and l + 64, ...), and the block's thread 0 writes
    // the block's sum to sums[block] (at most reduceSums blocks), which the CPU adds up in order. No atomics: the same
    // n and arguments give the same sum, to the last bit, on every run (as the threads and the pairs do not change).
    // gpuMin's and gpuMax's the same, the least or the greatest instead of a sum.
    for (auto &[kernelName, op] : reduceKernels)
    {
        auto kernel = device->getFunction(kernelName);
        auto valueType = kernel->getReturnType();
        auto headerType = entryParamType(llvm::PointerType::get(context, 0));
        llvm::SmallVector<llvm::Type *> params{i32, headerType, i32};
        for (auto &arg : llvm::drop_begin(kernel->args()))
        {
            params.push_back(entryParamType(arg.getType()));
        }

        auto variables = variablesOf[kernelName];
        for (auto &name : variables)
        {
            params.push_back(kernelVariableParamType(device->getNamedGlobal(name)->getValueType()));
        }

        auto random = reachesRandom(kernel);
        if (random)
        {
            params.push_back(llvm::Type::getInt64Ty(context));
        }

        auto hiddenCount = variables.size() + (random ? 1 : 0);

        auto entryType = llvm::FunctionType::get(llvm::Type::getVoidTy(context), params, false);
        auto entry = llvm::Function::Create(entryType, llvm::GlobalValue::ExternalLinkage,
                                            reduceEntryName(kernelName, op), *device);
        if (hiddenCount)
        {
            hiddenEntries.push_back({entry, variables, random});
        }
        makeEntry(entry, gpuBlockThreads, kernel);

        // the block's sums, in shared memory
        auto tileType = llvm::ArrayType::get(valueType, gpuBlockThreads);
        auto tile = new llvm::GlobalVariable(*device, tileType, false, llvm::GlobalValue::InternalLinkage,
                                             llvm::UndefValue::get(tileType), entry->getName() + ".tile", nullptr,
                                             llvm::GlobalValue::NotThreadLocal, 3);
        tile->setAlignment(llvm::Align(8));

        auto entryBlock = llvm::BasicBlock::Create(context, "entry", entry);
        auto loopBlock = llvm::BasicBlock::Create(context, "loop", entry);
        auto bodyBlock = llvm::BasicBlock::Create(context, "body", entry);
        auto addBlock = llvm::BasicBlock::Create(context, "add", entry);
        llvm::IRBuilder<> builder(entryBlock);
        auto i64 = builder.getInt64Ty();
        auto threads = entry->getArg(0);
        auto count = builder.CreateSExt(entry->getArg(2), i64, "n");
        auto thread = threadIndex(builder, target);
        auto local = blockValue(builder, target, BlockValue::Thread, 0);
        auto block = blockValue(builder, target, BlockValue::Block, 0);
        // an i64 index, so that i + threads does not wrap for an n near 2^31
        auto first = builder.CreateSExt(thread, i64);
        auto identity = reduceIdentity(valueType, op);
        // a thread past the threads adds nothing, but takes its place in the block's tree
        builder.CreateCondBr(builder.CreateICmpSLT(thread, threads), loopBlock, addBlock);

        builder.SetInsertPoint(loopBlock);
        auto index = builder.CreatePHI(i64, 2, "i");
        auto sum = builder.CreatePHI(valueType, 2, "sum");
        index->addIncoming(first, entryBlock);
        sum->addIncoming(identity, entryBlock);
        builder.CreateCondBr(builder.CreateICmpSLT(index, count), bodyBlock, addBlock);

        builder.SetInsertPoint(bodyBlock);
        auto call = builder.CreateCall(
            kernel, kernelArgs(builder, kernel, {index}, llvm::drop_end(llvm::drop_begin(entry->args(), 3), hiddenCount)));
        call->setCallingConv(kernel->getCallingConv());
        if (random)
        {
            randomCalls.push_back({call, {index}});
        }
        auto added = reduceCombine(builder, op, sum, call);
        index->addIncoming(builder.CreateAdd(index, builder.CreateSExt(threads, i64)), bodyBlock);
        sum->addIncoming(added, bodyBlock);
        builder.CreateBr(loopBlock);

        builder.SetInsertPoint(addBlock);
        auto mine = builder.CreatePHI(valueType, 2, "mine");
        mine->addIncoming(identity, entryBlock);
        mine->addIncoming(sum, loopBlock);
        auto slotOf = [&](llvm::Value *at) {
            return builder.CreateInBoundsGEP(tileType, tile, {builder.getInt32(0), at});
        };
        auto align = llvm::Align(valueType->getPrimitiveSizeInBits() / 8);
        builder.CreateAlignedStore(mine, slotOf(local), align);
        blockBarrier(builder, target);
        for (int32_t half = gpuBlockThreads / 2; half > 0; half /= 2)
        {
            auto pairBlock = llvm::BasicBlock::Create(context, "pair", entry);
            auto nextBlock = llvm::BasicBlock::Create(context, "paired", entry);
            builder.CreateCondBr(builder.CreateICmpULT(local, builder.getInt32(half)), pairBlock, nextBlock);
            builder.SetInsertPoint(pairBlock);
            auto mineSlot = slotOf(local);
            auto left = builder.CreateAlignedLoad(valueType, mineSlot, align);
            auto right = builder.CreateAlignedLoad(valueType, slotOf(builder.CreateAdd(local, builder.getInt32(half))), align);
            builder.CreateAlignedStore(reduceCombine(builder, op, left, right), mineSlot, align);
            builder.CreateBr(nextBlock);
            builder.SetInsertPoint(nextBlock);
            blockBarrier(builder, target);
        }

        // the sums are an array: { data, length, capacity }, data first
        auto writeBlock = llvm::BasicBlock::Create(context, "write", entry);
        auto doneBlock = llvm::BasicBlock::Create(context, "done", entry);
        builder.CreateCondBr(builder.CreateICmpEQ(local, builder.getInt32(0)), writeBlock, doneBlock);
        builder.SetInsertPoint(writeBlock);
        auto dataType = target.intel() ? llvm::PointerType::get(context, GenericPointerTypes::genericSpace)
                                       : llvm::PointerType::get(context, 0);
        auto data = builder.CreateAlignedLoad(dataType, entry->getArg(1), llvm::Align(8), "sums");
        auto blockSum = builder.CreateAlignedLoad(valueType, slotOf(builder.getInt32(0)), align);
        builder.CreateAlignedStore(blockSum, builder.CreateGEP(valueType, data, block), align);
        builder.CreateBr(doneBlock);

        builder.SetInsertPoint(doneBlock);
        builder.CreateRetVoid();
    }

    // the kernels themselves are the entries' to inline now
    for (auto &[kernelName, dimensionsLaunched] : launchKernels)
    {
        device->getFunction(kernelName)->setLinkage(llvm::GlobalValue::InternalLinkage);
    }

    for (auto &[kernelName, op] : reduceKernels)
    {
        device->getFunction(kernelName)->setLinkage(llvm::GlobalValue::InternalLinkage);
    }

    if (auto error = lowerHidden(*device, hiddenEntries, randomCalls, target))
    {
        return std::move(error);
    }

    // (and the ones inlining the kernels into their entries added back: a function a kernel calls that makes an
    // array, `new Array<number>(4)`)
    eraseLifetimeMarkers(*device);

    std::string verifyErrors;
    llvm::raw_string_ostream verifyStream(verifyErrors);
    if (llvm::verifyModule(*device, &verifyStream))
    {
        return makeError("the device module is not valid: " + verifyErrors);
    }

    // every function convergent, as clang has a CUDA or OpenCL one: a barrier (and what calls one) is not copied
    // into branches that a block's threads take apart, as O3's loop unswitching and jump threading did with
    // OpenCL's barrier, a plain function to them; a subgroup of Intel's then waits at one copy for its lanes at the
    // other for ever (NVIDIA's bar.sync counts its threads, whichever copy, so it ran there)
    for (auto &function : *device)
    {
        if (!function.isIntrinsic())
        {
            function.addFnAttr(llvm::Attribute::Convergent);
        }
    }

    // a function that says "tslang-intel-loop-unroll" (gpuMatMul's tiles) has its loops unrolled that many times on
    // Intel's GPUs instead of as their metadata asks (fully): Intel's compiler loads the shared memory of all of a
    // full unroll's steps ahead, and spills its registers to memory
    if (target.intel())
    {
        for (auto &function : *device)
        {
            auto unroll = function.getFnAttribute("tslang-intel-loop-unroll");
            unsigned count = 0;
            if (!unroll.isStringAttribute() || unroll.getValueAsString().getAsInteger(10, count))
            {
                continue;
            }

            for (auto &block : function)
            {
                auto terminator = block.getTerminator();
                if (!terminator || !terminator->getMetadata(llvm::LLVMContext::MD_loop))
                {
                    continue;
                }

                auto countNode = llvm::MDNode::get(
                    context, {llvm::MDString::get(context, "llvm.loop.unroll.count"),
                              llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(llvm::Type::getInt32Ty(context), count))});
                auto loop = llvm::MDNode::getDistinct(context, {nullptr, countNode});
                loop->replaceOperandWith(0, loop);
                terminator->setMetadata(llvm::LLVMContext::MD_loop, loop);
            }
        }
    }

    // O3: the kernel inlined into its entry, its locals in registers
    {
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;
        llvm::PassBuilder passBuilder(machine.get());
        passBuilder.registerModuleAnalyses(mam);
        passBuilder.registerCGSCCAnalyses(cgam);
        passBuilder.registerFunctionAnalyses(fam);
        passBuilder.registerLoopAnalyses(lam);
        passBuilder.crossRegisterProxies(lam, fam, cgam, mam);
        passBuilder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3).run(*device, mam);
    }

    // SPIR-V has a block come after every block that dominates it, and LLVM's backend writes them in the order the
    // function has them: reverse post-order is such an order (the Math library's loops were not)
    if (target.intel())
    {
        // OpenCL's to_local(p) of a pointer the optimizer has followed to its object is known here: the Intel driver
        // has no to_local for a pointer to an array, which is what the backend types a shared array's pointer as
        // (the GPU did not load the module), so it is not asked
        if (auto toLocal = device->getFunction("_Z8to_localPv"))
        {
            auto i64 = llvm::Type::getInt64Ty(context);
            for (auto user : llvm::make_early_inc_range(toLocal->users()))
            {
                auto call = llvm::dyn_cast<llvm::CallInst>(user);
                if (!call || call->getCalledFunction() != toLocal)
                {
                    continue;
                }

                auto pointer = call->getArgOperand(0);
                auto object = llvm::getUnderlyingObject(pointer, 0);
                auto space = llvm::cast<llvm::PointerType>(object->getType())->getAddressSpace();
                auto resultType = llvm::cast<llvm::PointerType>(call->getType());
                auto local = llvm::ConstantExpr::getIntToPtr(llvm::ConstantInt::get(i64, 1), resultType);
                auto notLocal = llvm::ConstantPointerNull::get(resultType);
                llvm::Value *result;
                if (space != 4)
                {
                    result = space == 3 ? (llvm::Constant *)local : notLocal;
                }
                else
                {
                    // known only on the GPU: whether it is in one of the shared arrays of the kernels that reach
                    // the function (theirs already, so no kernel has more of the work-group's memory)
                    llvm::IRBuilder<> builder(call);
                    auto address = builder.CreatePtrToInt(pointer, i64);
                    llvm::Value *inside = builder.getFalse();
                    for (auto shared : sharedArraysReaching(*device, call->getFunction()))
                    {
                        auto first = builder.CreatePtrToInt(builder.CreateAddrSpaceCast(shared, pointer->getType()), i64);
                        auto size = device->getDataLayout().getTypeAllocSize(shared->getValueType());
                        auto end = builder.CreateAdd(first, llvm::ConstantInt::get(i64, size));
                        inside = builder.CreateOr(inside, builder.CreateAnd(builder.CreateICmpUGE(address, first),
                                                                            builder.CreateICmpULT(address, end)));
                    }

                    result = builder.CreateSelect(inside, local, notLocal);
                }

                call->replaceAllUsesWith(result);
                call->eraseFromParent();
            }
        }

        for (auto &function : *device)
        {
            if (function.isDeclaration())
            {
                continue;
            }

            // Math.min and Math.max: the backend makes llvm.minimum and maximum OpenCL's fmin and fmax, which give the
            // other number for a NaN (#2543). A NaN is chosen for them here, after the optimizer, which could make it
            // the one operation again
            for (auto &instruction : llvm::make_early_inc_range(llvm::instructions(function)))
            {
                auto call = llvm::dyn_cast<llvm::IntrinsicInst>(&instruction);
                if (!call || (call->getIntrinsicID() != llvm::Intrinsic::minimum &&
                              call->getIntrinsicID() != llvm::Intrinsic::maximum))
                {
                    continue;
                }

                auto left = call->getArgOperand(0), right = call->getArgOperand(1);
                llvm::IRBuilder<> builder(call->getNextNode());
                auto either = builder.CreateFCmpUNO(left, right);
                // (a number and a NaN add up to a NaN)
                auto result = builder.CreateSelect(either, builder.CreateFAdd(left, right), call);
                call->replaceUsesWithIf(result, [&](llvm::Use &use) { return use.getUser() != result; });
            }

            // OpenCL's SPIR-V selects between vectors by a vector of conditions, not one (which the optimizer
            // makes of vector code: gpuMatMul's kernels' masks): the one condition for each element
            for (auto &instruction : llvm::make_early_inc_range(llvm::instructions(function)))
            {
                auto select = llvm::dyn_cast<llvm::SelectInst>(&instruction);
                auto vectorType = select ? llvm::dyn_cast<llvm::FixedVectorType>(select->getType()) : nullptr;
                if (vectorType && !select->getCondition()->getType()->isVectorTy())
                {
                    llvm::IRBuilder<> builder(select);
                    select->setCondition(
                        builder.CreateVectorSplat(vectorType->getNumElements(), select->getCondition()));
                }
            }

            llvm::removeUnreachableBlocks(function);
            llvm::ReversePostOrderTraversal<llvm::Function *> order(&function);
            llvm::BasicBlock *previous = nullptr;
            for (auto block : order)
            {
                if (previous)
                {
                    block->moveAfter(previous);
                }

                previous = block;
            }
        }
    }

    // TSLANG_GPU_DUMP also writes the module as the backend gets it, optimized (<path>.<arch>.ll): SPIR-V is binary
    if (auto dumpTo = llvm::sys::Process::GetEnv("TSLANG_GPU_DUMP"); dumpTo && !dumpTo->empty())
    {
        std::error_code ec;
        llvm::raw_fd_ostream out(*dumpTo + "." + target.arch + ".ll", ec, llvm::sys::fs::OF_Text);
        if (!ec)
        {
            device->print(out, nullptr);
        }
    }

    // NVIDIA: PTX text; AMD: an object, linked into a code object below; Intel: the SPIR-V binary
    llvm::SmallString<0> emitted;
    llvm::raw_svector_ostream emittedStream(emitted);
    llvm::legacy::PassManager codegen;
    if (machine->addPassesToEmitFile(codegen, emittedStream, nullptr,
                                     target.kind == GpuTarget::Nvidia ? llvm::CodeGenFileType::AssemblyFile
                                                                      : llvm::CodeGenFileType::ObjectFile))
    {
        return makeError("the " + triple.str() + " backend cannot emit code");
    }

    codegen.run(*device);
    if (!diagnosed.errors.empty())
    {
        return makeError(diagnosed.errors);
    }

    std::string code;
    if (target.amd())
    {
        auto codeObject = linkCodeObject(emitted);
        if (!codeObject)
        {
            return codeObject.takeError();
        }

        code = std::move(*codeObject);
    }
    else
    {
        code = emitted.str().str();
    }

    if (auto dumpTo = llvm::sys::Process::GetEnv("TSLANG_GPU_DUMP"); dumpTo && !dumpTo->empty())
    {
        std::error_code ec;
        llvm::raw_fd_ostream out(*dumpTo + "." + target.arch, ec, llvm::sys::fs::OF_None);
        if (!ec)
        {
            out << code;
        }
    }

    return code;
}

} // namespace

// A kernel that uses its block's builtins (gpuBarrier, gpuShared, gpuThreadIndex, gpuBlockIndex), itself or in
// what it calls, runs as a GPU's block of threads: a call of it in the program's CPU code is an error. The CPU code
// is every function the @kernels do not reach. (A call through a function value is not seen here: that stops the
// program when it runs, stopBlockBuiltinsOnCpu.) gpuBlockSize() is not one: it has a value on the CPU too.
static llvm::Error refuseBlockBuiltinsOnCpu(llvm::Module &module)
{
    if (llvm::none_of(module, [](llvm::Function &function) {
            return function.isDeclaration() && isBlockBuiltin(function.getName()) &&
                   blockBuiltinOf(function.getName()).first != BLOCK_SIZE_STUB;
        }))
    {
        return llvm::Error::success();
    }

    // per function, the first block builtin it reaches ("" for none)
    std::map<llvm::Function *, std::string> reached;
    std::function<std::string(llvm::Function *)> builtinOf = [&](llvm::Function *function) -> std::string {
        if (auto found = reached.find(function); found != reached.end())
        {
            return found->second;
        }

        reached[function] = "";
        if (function->isDeclaration())
        {
            auto name = blockBuiltinOf(function->getName()).first;
            std::string what = name == THREAD_INDEX_STUB    ? "gpuThreadIndex()"
                               : name == BLOCK_INDEX_STUB  ? "gpuBlockIndex()"
                               : name == BARRIER_STUB      ? "gpuBarrier()"
                               : name.starts_with(SHARED_STUB_PREFIX) ? "gpuShared()"
                               : name.starts_with(MATMUL_STUB_PREFIX) ? "gpuMatMul()"
                                                                      : warpBuiltinWhat(name);
            reached[function] = what;
            return what;
        }

        for (auto &instruction : llvm::instructions(*function))
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(&instruction))
            {
                if (auto callee = llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts()))
                {
                    if (auto what = builtinOf(callee); !what.empty())
                    {
                        reached[function] = what;
                        return what;
                    }
                }
            }
        }

        return "";
    };

    llvm::SmallVector<llvm::Function *> kernels;
    for (auto &function : module)
    {
        if (!function.isDeclaration() && function.hasFnAttribute(KERNEL_ATTR))
        {
            kernels.push_back(&function);
        }
    }

    auto gpuSide = reachedFrom(kernels);
    for (auto &function : module)
    {
        if (function.isDeclaration() || gpuSide.count(&function))
        {
            continue;
        }

        for (auto &instruction : llvm::instructions(function))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(&instruction);
            if (!call)
            {
                continue;
            }

            auto callee = llvm::dyn_cast<llvm::Function>(call->getCalledOperand()->stripPointerCasts());
            if (!callee || callee->isDeclaration())
            {
                continue;
            }

            if (auto what = builtinOf(callee); !what.empty())
            {
                std::string place;
                if (auto location = call->getDebugLoc())
                {
                    place = " (line " + std::to_string(location.getLine()) + ")";
                }

                return makeError("'" + function.getName() + "' calls '" + callee->getName() + "' on the CPU" + place +
                                 ", which uses " + what +
                                 ": that is a GPU block's, and the CPU has no block (gpuLaunch the kernel)");
            }
        }
    }

    return llvm::Error::success();
}

// In the program's CPU code the block's builtins stop it (GpuRuntime.c's __tslang_gpu_cpu_only, which says which):
// a kernel that uses them runs as a GPU's block of threads, not as a function called on the CPU. gpuBlockSize()
// is the block's size there too.
static void stopBlockBuiltinsOnCpu(llvm::Module &module)
{
    auto &context = module.getContext();
    auto ptr = llvm::PointerType::getUnqual(context);
    llvm::SmallVector<llvm::Function *> stubs;
    for (auto &function : module)
    {
        if (function.isDeclaration() && isBlockBuiltin(function.getName()))
        {
            stubs.push_back(&function);
        }
    }

    for (auto stub : stubs)
    {
        auto [name, dimension] = blockBuiltinOf(stub->getName());
        std::string what = name == THREAD_INDEX_STUB    ? "gpuThreadIndex()"
                           : name == BLOCK_INDEX_STUB  ? "gpuBlockIndex()"
                           : name == BARRIER_STUB      ? "gpuBarrier()"
                           : name == BLOCK_SIZE_STUB   ? "gpuBlockSize()"
                           : name.starts_with(SHARED_STUB_PREFIX) ? "gpuShared()"
                           : name.starts_with(MATMUL_STUB_PREFIX) ? "gpuMatMul()"
                                                                  : warpBuiltinWhat(name);
        for (auto user : llvm::make_early_inc_range(stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call)
            {
                continue;
            }

            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                call = llvm::changeToCall(invoke);
            }

            llvm::IRBuilder<> builder(call);
            if (name == BLOCK_SIZE_STUB)
            {
                // the kernel's block, when the function is a kernel that says it
                auto shape = kernelBlock(call->getFunction());
                call->replaceAllUsesWith(llvm::ConstantInt::get(call->getType(), shape.size[dimension]));
            }
            else
            {
                auto stop = module.getOrInsertFunction("__tslang_gpu_cpu_only",
                                                       llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr}, false));
                builder.CreateCall(stop, {builder.CreateGlobalString(what, ".gpu.cpu_only")});
                if (!call->getType()->isVoidTy())
                {
                    call->replaceAllUsesWith(llvm::Constant::getNullValue(call->getType()));
                }
            }

            call->eraseFromParent();
        }

        stub->eraseFromParent();
    }
}

// `gpuBatch` begins with `__tslang_gpu_batch_begin()` (mlirGenGpuBatch); the runtime is given the collector's
// allocator there, GC_malloc_uncollectable and GC_free, to keep its table of the arrays the GPU holds in, which the
// collector scans: so those arrays stay alive until the batch ends (GpuRuntime.c). Under -mm=rc, which has no
// collector, nulls: the batch holds references to its arrays instead (__tslang_gpu_hold).
static void passCollectorToBatches(llvm::Module &module, bool refCounted)
{
    auto begin = module.getFunction("__tslang_gpu_batch_begin");
    if (!begin || !begin->isDeclaration() || begin->arg_size() != 0)
    {
        return;
    }

    auto &context = module.getContext();
    auto ptr = llvm::PointerType::getUnqual(context);
    auto sizeType = module.getDataLayout().getIntPtrType(context);
    // (-mm=rc has no collector: the runtime's own malloc and free, and its batch holds references instead,
    // __tslang_gpu_hold)
    llvm::Value *alloc = llvm::ConstantPointerNull::get(ptr);
    llvm::Value *release = alloc;
    if (!refCounted)
    {
        alloc = module.getOrInsertFunction("GC_malloc_uncollectable", llvm::FunctionType::get(ptr, {sizeType}, false))
                    .getCallee();
        release = module.getOrInsertFunction("GC_free", llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr}, false))
                      .getCallee();
    }

    begin->setName("__tslang_gpu_batch_begin.old");
    auto newBegin = llvm::Function::Create(
        llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr, ptr}, false), begin->getLinkage(),
        "__tslang_gpu_batch_begin", module);
    newBegin->copyAttributesFrom(begin);
    for (auto user : llvm::make_early_inc_range(begin->users()))
    {
        auto call = llvm::dyn_cast<llvm::CallBase>(user);
        if (!call || call->getCalledOperand() != begin)
        {
            continue;
        }

        llvm::SmallVector<llvm::Value *> args{alloc, release};
        llvm::Instruction *replacement;
        if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
        {
            replacement = llvm::InvokeInst::Create(newBegin, invoke->getNormalDest(), invoke->getUnwindDest(), args, "",
                                                   invoke->getIterator());
        }
        else
        {
            replacement = llvm::CallInst::Create(newBegin, args, "", call->getIterator());
        }

        replacement->setDebugLoc(call->getDebugLoc());
        call->eraseFromParent();
    }

    if (begin->use_empty())
    {
        begin->eraseFromParent();
    }
}

// The collector's functions a device's runtime keeps the program's arrays on it with: a constant table. Under -mm=rc
// and own there is no collector: the handle is a counted block the runtime makes (`countedAlloc`), and its last release
// gives the array's memory back (OwnershipRoutineLogic's GpuArrayType and NpuArrayType)
static llvm::Constant *collectorFunctions(llvm::Module &module, bool refCounted, const char *countedAlloc,
                                          const char *name)
{
    auto &context = module.getContext();
    auto ptr = llvm::PointerType::getUnqual(context);
    auto sizeType = module.getDataLayout().getIntPtrType(context);
    auto tableType = llvm::ArrayType::get(ptr, 3);
    llvm::Constant *table;
    if (refCounted)
    {
        auto alloc = module.getOrInsertFunction(countedAlloc, llvm::FunctionType::get(ptr, {sizeType}, false));
        auto none = llvm::ConstantPointerNull::get(ptr);
        table = llvm::ConstantArray::get(tableType, {llvm::cast<llvm::Constant>(alloc.getCallee()), none, none});
    }
    else
    {
        auto alloc = module.getOrInsertFunction("GC_malloc_atomic", llvm::FunctionType::get(ptr, {sizeType}, false));
        auto link = module.getOrInsertFunction("GC_general_register_disappearing_link",
                                               llvm::FunctionType::get(llvm::Type::getInt32Ty(context), {ptr, ptr}, false));
        auto collect = module.getOrInsertFunction("GC_gcollect",
                                                  llvm::FunctionType::get(llvm::Type::getVoidTy(context), {}, false));
        table = llvm::ConstantArray::get(
            tableType, {llvm::cast<llvm::Constant>(alloc.getCallee()), llvm::cast<llvm::Constant>(link.getCallee()),
                        llvm::cast<llvm::Constant>(collect.getCallee())});
    }

    return new llvm::GlobalVariable(module, tableType, true, llvm::GlobalValue::PrivateLinkage, table, name);
}

// npuArray (MLIRGenImpl::mlirGenNpuArray) calls `__tslang_npu_array_from(array)` or `__tslang_npu_array_zeros(n)`; each
// becomes a call of the runtime's __tslang_npu_array_new(array or null, n, collector) (NpuRuntime.c), with the
// collector's functions as a GpuArray's
static llvm::Error lowerNpuArrayStubs(llvm::Module &module, bool refCounted)
{
    auto &context = module.getContext();
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::getUnqual(context);
    llvm::Constant *collector = nullptr;
    for (auto name : {"__tslang_npu_array_from", "__tslang_npu_array_zeros"})
    {
        auto stub = module.getFunction(name);
        if (!stub || !stub->isDeclaration())
        {
            continue;
        }

        auto runtime =
            module.getOrInsertFunction("__tslang_npu_array_new", llvm::FunctionType::get(ptr, {ptr, i64, ptr}, false));
        for (auto user : llvm::make_early_inc_range(stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call || call->getCalledOperand() != stub)
            {
                return makeError("an NpuArray stub is used other than called: " + stub->getName());
            }

            // inside a try it is an invoke; the runtime throws nothing (it stops the program)
            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                call = llvm::changeToCall(invoke);
            }

            if (!collector)
            {
                collector = collectorFunctions(module, refCounted, "__tslang_npu_array_counted_alloc", ".npu.collector");
            }

            llvm::IRBuilder<> builder(call);
            auto given = call->getArgOperand(0);
            llvm::Value *from = llvm::ConstantPointerNull::get(ptr), *count = llvm::ConstantInt::get(i64, 0);
            if (given->getType()->isPointerTy())
                from = given;
            else
                count = builder.CreateSExtOrTrunc(given, i64);
            auto replacement = builder.CreateCall(runtime, {from, count, collector});
            replacement->setDebugLoc(call->getDebugLoc());
            call->replaceAllUsesWith(replacement);
            call->eraseFromParent();
        }

        stub->eraseFromParent();
    }

    return llvm::Error::success();
}

// gpuArray, gpuRead, gpuWrite and gpuFree (mlirGenGpuArray) call stubs named
// `__tslang_gpu_array_<what>|<element size>|<element type>`, one per element type; each becomes a call of the
// runtime's (GpuRuntime.c):
//   from(array) and zeros(n)  __tslang_gpu_array_new(images, count, array or null, n, element size, collector): the
//                             table of the program's kernels says which GPU, so a program with none has no GpuArray
//                             either; collector is the collector's functions the runtime keeps the GpuArray with
//   read(d, array)            __tslang_gpu_array_read(d, array, element size), and write the same
//   write_part(d, array, at, from, count)   __tslang_gpu_array_write_part(d, array, element size, at, from, count)
//   free(d)                   __tslang_gpu_array_free(d)
//   length(d)                 __tslang_gpu_array_length(d)
//   back(array)               __tslang_gpu_array_back(array): an array a batch keeps on the GPU is the CPU's again
//                             (gpuFilter's own code, before it reads and sizes its arrays on the CPU)
// The collector's functions (GC_malloc_atomic, GC_general_register_disappearing_link, GC_gcollect) are a constant
// table `.gpu.collector`: the runtime is not linked with the collector (see passCollectorToBatches). The GpuArray
// the program holds is the collector's, so the runtime learns when the program no longer holds one and gives its
// GPU memory back (GpuRuntime.c). GpuArray is -mm=gc only, so the program has the collector.
static llvm::Error lowerGpuArrayStubs(llvm::Module &module, llvm::Constant *images, llvm::Constant *imageCount,
                                      bool refCounted)
{
    auto &context = module.getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::getUnqual(context);
    auto voidType = llvm::Type::getVoidTy(context);

    llvm::Constant *collector = nullptr;
    auto collectorTable = [&]() {
        if (!collector)
            collector = collectorFunctions(module, refCounted, "__tslang_gpu_array_counted_alloc", ".gpu.collector");
        return collector;
    };

    std::vector<llvm::Function *> arrayStubs;
    for (auto &function : module)
    {
        if (function.isDeclaration() && function.getName().starts_with("__tslang_gpu_array_") &&
            function.getName().contains('|'))
        {
            arrayStubs.push_back(&function);
        }
    }

    for (auto stub : arrayStubs)
    {
        auto [what, rest] = stub->getName().drop_front(sizeof("__tslang_gpu_array_") - 1).split('|');
        int32_t elementSize = 0;
        if (rest.split('|').first.getAsInteger(10, elementSize))
        {
            return makeError("bad GpuArray stub " + stub->getName());
        }

        auto made = what == "from" || what == "zeros";
        // A file that launches no kernel has no table of kernels to choose the GPU by, but another file of the
        // program may launch (#2535: the array made here, the kernel in an imported file): no table, and the runtime
        // takes the GPU the program's kernels run on, or the first one there is.
        if (made && !images)
        {
            images = llvm::ConstantPointerNull::get(ptr);
            imageCount = llvm::ConstantInt::get(i32, 0);
        }

        llvm::FunctionCallee runtime;
        if (made)
            runtime = module.getOrInsertFunction("__tslang_gpu_array_new",
                                                 llvm::FunctionType::get(ptr, {ptr, i32, ptr, i64, i32, ptr}, false));
        else if (what == "length")
            runtime = module.getOrInsertFunction("__tslang_gpu_array_length",
                                                 llvm::FunctionType::get(i64, {ptr}, false));
        else if (what == "read" || what == "write" || what == "permute")
            runtime = module.getOrInsertFunction(("__tslang_gpu_array_" + what).str(),
                                                 llvm::FunctionType::get(voidType, {ptr, ptr, i32}, false));
        else if (what == "write_part")
            runtime = module.getOrInsertFunction(
                "__tslang_gpu_array_write_part",
                llvm::FunctionType::get(voidType, {ptr, ptr, i32, i64, i64, i64}, false));
        else if (what == "free" || what == "back")
            runtime = module.getOrInsertFunction(("__tslang_gpu_array_" + what).str(),
                                                 llvm::FunctionType::get(voidType, {ptr}, false));
        else
            return makeError("bad GpuArray stub " + stub->getName());

        for (auto user : llvm::make_early_inc_range(stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call || call->getCalledOperand() != stub)
            {
                return makeError("a GpuArray stub is used other than called: " + stub->getName());
            }

            // inside a try it is an invoke; the runtime throws nothing (it stops the program)
            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                call = llvm::changeToCall(invoke);
            }

            llvm::IRBuilder<> builder(call);
            auto size = llvm::ConstantInt::get(i32, elementSize);
            llvm::SmallVector<llvm::Value *> args;
            if (what == "from")
                args = {images, imageCount, call->getArgOperand(0), llvm::ConstantInt::get(i64, 0), size,
                        collectorTable()};
            else if (what == "zeros")
                args = {images, imageCount, llvm::ConstantPointerNull::get(ptr),
                        builder.CreateSExtOrTrunc(call->getArgOperand(0), i64), size, collectorTable()};
            else if (what == "free" || what == "length" || what == "back")
                args = {call->getArgOperand(0)};
            else if (what == "write_part")
                args = {call->getArgOperand(0), call->getArgOperand(1), size, call->getArgOperand(2),
                        call->getArgOperand(3), call->getArgOperand(4)};
            else
                args = {call->getArgOperand(0), call->getArgOperand(1), size};

            auto replacement = builder.CreateCall(runtime, args);
            replacement->setDebugLoc(call->getDebugLoc());
            if (!call->getType()->isVoidTy())
            {
                llvm::Value *result = replacement;
                // the length is the call's index type
                if (result->getType() != call->getType() && call->getType()->isIntegerTy())
                    result = builder.CreateSExtOrTrunc(result, call->getType());
                call->replaceAllUsesWith(result);
            }

            call->eraseFromParent();
        }

        stub->eraseFromParent();
    }

    return llvm::Error::success();
}

// An array header { data, length, capacity } in a function's frame (a typed array's view, gpuLocal's array): with
// the word a heap block has in front of its payload (Defines.h, HEAP_BLOCK_IMMORTAL), set immortal, so that -mm=rc's
// retains and releases of the array leave it alone, as they leave a literal; under gc nothing reads the word. The
// header's place, after the word.
static llvm::Value *frameArrayHeader(llvm::IRBuilder<> &entry, llvm::StructType *headerType, const char *name)
{
    auto i64 = entry.getInt64Ty();
    auto blockType = llvm::StructType::get(entry.getContext(), {i64, headerType});
    auto block = entry.CreateAlloca(blockType, nullptr, llvm::Twine(name) + ".block");
    entry.CreateStore(llvm::ConstantInt::getAllOnesValue(i64), entry.CreateStructGEP(blockType, block, 0));
    // (the header by the name it had before it had a word in front)
    return entry.CreateStructGEP(blockType, block, 1, name);
}

// A typed array's view (MLIRGenImpl::mlirGenTypedArrayView): each call of a stub `__tslang_gpu_view|<T>(data,
// length)` becomes an array header { data, length, length } in the calling function's frame, which the call's
// value is: a T[] of the typed array's own elements, for the launch or kernel call it was made for
static void lowerTypedArrayViews(llvm::Module &module)
{
    auto &context = module.getContext();
    auto i64 = llvm::Type::getInt64Ty(context);
    llvm::SmallVector<llvm::Function *> stubs;
    for (auto &function : module)
    {
        if (function.isDeclaration() && function.getName().starts_with("__tslang_gpu_view|"))
        {
            stubs.push_back(&function);
        }
    }

    for (auto stub : stubs)
    {
        for (auto user : llvm::make_early_inc_range(stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call || call->getCalledOperand() != stub)
            {
                continue;
            }

            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                call = llvm::changeToCall(invoke);
            }

            auto data = call->getArgOperand(0);
            auto headerType = llvm::StructType::get(context, {data->getType(), i64, i64});
            llvm::IRBuilder<> entryBuilder(&*call->getFunction()->getEntryBlock().getFirstInsertionPt());
            auto header = frameArrayHeader(entryBuilder, headerType, ".gpu.view");
            llvm::IRBuilder<> builder(call);
            auto length = builder.CreateSExtOrTrunc(call->getArgOperand(1), i64);
            builder.CreateStore(data, builder.CreateStructGEP(headerType, header, 0));
            builder.CreateStore(length, builder.CreateStructGEP(headerType, header, 1));
            builder.CreateStore(length, builder.CreateStructGEP(headerType, header, 2));
            call->replaceAllUsesWith(header);
            call->eraseFromParent();
        }

        stub->eraseFromParent();
    }
}

// gpuLocal<T>(n) (MLIRGenImpl's mlirGenGpuBlockBuiltin), a call of `__tslang_gpu_local|<element size>|<n>`: an
// array of the thread's own, on its stack, in a kernel and on the CPU alike. Its elements and its header are the
// calling function's (allocas in its entry block), zeroed each time the call is reached, as a new array would be;
// it lives as long as that call of the function does.
static void lowerLocalArrays(llvm::Module &module)
{
    auto &context = module.getContext();
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::get(context, 0);
    auto headerType = llvm::StructType::get(context, {ptr, i64, i64});
    for (auto &function : llvm::make_early_inc_range(module))
    {
        llvm::SmallVector<llvm::StringRef, 3> parts;
        function.getName().split(parts, '|');
        unsigned elementSize = 0;
        uint64_t count = 0;
        if (!function.isDeclaration() || parts.size() != 3 || parts[0] != "__tslang_gpu_local" ||
            parts[1].getAsInteger(10, elementSize) || parts[2].getAsInteger(10, count))
        {
            continue;
        }

        auto storageType = llvm::ArrayType::get(llvm::IntegerType::get(context, elementSize * 8), count);
        auto bytes = module.getDataLayout().getTypeAllocSize(storageType);
        for (auto user : llvm::make_early_inc_range(function.users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            if (!call || call->getCalledOperand() != &function)
            {
                continue;
            }

            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                call = llvm::changeToCall(invoke);
            }

            auto caller = call->getFunction();
            llvm::IRBuilder<> entry(&*caller->getEntryBlock().getFirstInsertionPt());
            auto storage = entry.CreateAlloca(storageType, nullptr, ".gpu.local");
            storage->setAlignment(llvm::Align(8));
            auto header = frameArrayHeader(entry, headerType, ".gpu.local.header");

            llvm::IRBuilder<> builder(call);
            builder.CreateMemSet(storage, builder.getInt8(0), bytes, llvm::Align(8));
            builder.CreateStore(storage, builder.CreateStructGEP(headerType, header, 0));
            builder.CreateStore(llvm::ConstantInt::get(i64, count), builder.CreateStructGEP(headerType, header, 1));
            builder.CreateStore(llvm::ConstantInt::get(i64, count), builder.CreateStructGEP(headerType, header, 2));
            call->replaceAllUsesWith(header);
            call->eraseFromParent();
        }

        if (function.use_empty())
        {
            function.eraseFromParent();
        }
    }
}

// Launches in a row (docs/gpu.md): gpuLaunch calls one after another, or a loop of them, with nothing between that
// reads or writes the program's memory, keep their arrays on the GPU from the first to the last, as in a gpuBatch:
// each is copied in once and back once, not at every launch. That nothing in between does is proved here on the
// launches as the program has them (__tslang_gpu_run calls): between them only locals (allocas the program reads
// and writes only through loads and stores, the launches' own argument tables) and arrays' lengths (a header's
// second and third fields, which no kernel changes) are read, only locals written, and nothing else called. A
// read of an element, a call of a function (print, a closure, an allocation), an exception's way, all end the row
// before them. The row is bracketed by __tslang_gpu_launches_begin/end (GpuRuntime.c), before the first launch
// and after the last one (a loop's: in its preheader, and at each of its exits); unlike gpuBatch's, each launch in
// it still waits for its kernel, so that a kernel's fault is reported by its name and stops the program before
// the next launch, as without the row.

// a local the program only loads and stores (or hands a launch as its argument table, or a function that only
// loads and stores through it: the helper that grows an array a variable holds, given the variable): not an
// array's elements, which a launch would have reached through the array's header
static bool onlyLoadedAndStored(llvm::Value *pointer, llvm::Function *run, int callDepth)
{
    llvm::SmallVector<llvm::Value *, 8> work{pointer};
    llvm::SmallPtrSet<llvm::Value *, 8> seen;
    while (!work.empty())
    {
        auto value = work.pop_back_val();
        if (!seen.insert(value).second)
        {
            continue;
        }

        for (auto &use : value->uses())
        {
            auto user = use.getUser();
            if (auto load = llvm::dyn_cast<llvm::LoadInst>(user))
            {
                if (load->isVolatile() || load->isAtomic())
                {
                    return false;
                }

                continue;
            }

            if (auto store = llvm::dyn_cast<llvm::StoreInst>(user))
            {
                // its address stored somewhere: reached some other way too
                if (store->getValueOperand() == value || store->isVolatile() || store->isAtomic())
                {
                    return false;
                }

                continue;
            }

            if (auto gep = llvm::dyn_cast<llvm::GetElementPtrInst>(user))
            {
                work.push_back(gep);
                continue;
            }

            if (auto call = llvm::dyn_cast<llvm::CallBase>(user))
            {
                auto callee = call->getCalledFunction();
                if (callee == run && call->isArgOperand(&use))
                {
                    continue;
                }

                if (auto intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call))
                {
                    if (intrinsic->isLifetimeStartOrEnd() || llvm::isa<llvm::DbgInfoIntrinsic>(intrinsic))
                    {
                        continue;
                    }
                }
                else if (callDepth > 0 && callee && !callee->isDeclaration() && !callee->isVarArg() &&
                         call->isArgOperand(&use) &&
                         onlyLoadedAndStored(callee->getArg(call->getArgOperandNo(&use)), run, callDepth - 1))
                {
                    continue;
                }
            }

            return false;
        }
    }

    return true;
}

static bool isPlainLocal(llvm::AllocaInst *alloca, llvm::Function *run)
{
    return onlyLoadedAndStored(alloca, run, 1);
}

struct LaunchRowCheck
{
    llvm::Function *run;
    llvm::DenseMap<llvm::AllocaInst *, bool> plain;

    bool local(llvm::Value *pointer)
    {
        auto alloca = llvm::dyn_cast<llvm::AllocaInst>(llvm::getUnderlyingObject(pointer));
        if (!alloca)
        {
            return false;
        }

        auto found = plain.find(alloca);
        if (found != plain.end())
        {
            return found->second;
        }

        auto isPlain = isPlainLocal(alloca, run);
        plain[alloca] = isPlain;
        return isPlain;
    }

    // an array as a local, a parameter or a constant holds it (the empty array), or chosen from those
    bool heldArray(llvm::Value *value, int depth)
    {
        value = value->stripPointerCasts();
        if (llvm::isa<llvm::Argument>(value) || llvm::isa<llvm::GlobalVariable>(value))
        {
            return true;
        }

        if (auto load = llvm::dyn_cast<llvm::LoadInst>(value))
        {
            return local(load->getPointerOperand());
        }

        if (depth <= 0)
        {
            return false;
        }

        if (auto select = llvm::dyn_cast<llvm::SelectInst>(value))
        {
            return heldArray(select->getTrueValue(), depth - 1) && heldArray(select->getFalseValue(), depth - 1);
        }

        if (auto phi = llvm::dyn_cast<llvm::PHINode>(value))
        {
            for (auto &incoming : phi->incoming_values())
            {
                if (!heldArray(incoming, depth - 1))
                {
                    return false;
                }
            }

            return true;
        }

        return false;
    }

    // whether `inst` may be between the launches of a row (or is one of them)
    bool allows(llvm::Instruction &inst)
    {
        if (inst.isEHPad())
        {
            return false;
        }

        if (auto call = llvm::dyn_cast<llvm::CallBase>(&inst))
        {
            // an invoke has an exception's way out of the row
            if (!llvm::isa<llvm::CallInst>(call))
            {
                return false;
            }

            auto callee = call->getCalledFunction();
            if (!callee)
            {
                return false;
            }

            if (callee == run)
            {
                return true;
            }

            // what a launch hands the runtime before it (the kernel's prints, the classes' tables)
            auto name = callee->getName();
            if (name == "__tslang_gpu_print_to" || name == "__tslang_gpu_vtables_to")
            {
                return true;
            }

            if (auto intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call))
            {
                return intrinsic->isLifetimeStartOrEnd() || llvm::isa<llvm::DbgInfoIntrinsic>(intrinsic) ||
                       intrinsic->getIntrinsicID() == llvm::Intrinsic::assume;
            }

            return false;
        }

        if (auto load = llvm::dyn_cast<llvm::LoadInst>(&inst))
        {
            if (load->isVolatile() || load->isAtomic())
            {
                return false;
            }

            if (local(load->getPointerOperand()))
            {
                return true;
            }

            // an array's length or capacity: of an array a local, a parameter or a constant holds (an element of
            // the same layout, a tuple's, is reached through its array's data, and is not one)
            if (auto gep = llvm::dyn_cast<llvm::GEPOperator>(load->getPointerOperand()))
            {
                if (isArrayHeader(gep->getSourceElementType()) && gep->getNumIndices() == 2 &&
                    heldArray(gep->getPointerOperand(), 4))
                {
                    auto first = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
                    auto field = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(2));
                    return first && first->isZero() && field &&
                           (field->getZExtValue() == 1 || field->getZExtValue() == 2);
                }
            }

            return false;
        }

        if (auto store = llvm::dyn_cast<llvm::StoreInst>(&inst))
        {
            return !store->isVolatile() && !store->isAtomic() && local(store->getPointerOperand());
        }

        return !inst.mayReadOrWriteMemory() && !inst.mayThrow();
    }

    bool isLaunch(llvm::Instruction &inst)
    {
        auto call = llvm::dyn_cast<llvm::CallInst>(&inst);
        return call && call->getCalledFunction() == run;
    }
};

static void rowsOfLoop(llvm::Loop *loop, LaunchRowCheck &check, llvm::SmallVectorImpl<llvm::Loop *> &rows)
{
    bool launches = false;
    bool allowed = true;
    for (auto block : loop->blocks())
    {
        for (auto &inst : *block)
        {
            launches |= check.isLaunch(inst);
            allowed = allowed && check.allows(inst);
        }
    }

    if (launches && allowed)
    {
        rows.push_back(loop);
        return;
    }

    for (auto inner : loop->getSubLoops())
    {
        rowsOfLoop(inner, check, rows);
    }
}

static void keepLaunchRowsOnGpu(llvm::Module &module)
{
    auto run = module.getFunction("__tslang_gpu_run");
    if (!run)
    {
        return;
    }

    auto &context = module.getContext();
    auto ptr = llvm::PointerType::getUnqual(context);
    auto voidType = llvm::Type::getVoidTy(context);
    // -mm=gc only, as gpuBatch: the runtime's table of the arrays is the collector's to see
    // (passCollectorToBatches)
    if (!module.getFunction("GC_init"))
    {
        return;
    }

    auto sizeType = module.getDataLayout().getIntPtrType(context);
    llvm::Value *alloc =
        module.getOrInsertFunction("GC_malloc_uncollectable", llvm::FunctionType::get(ptr, {sizeType}, false))
            .getCallee();
    llvm::Value *release =
        module.getOrInsertFunction("GC_free", llvm::FunctionType::get(voidType, {ptr}, false)).getCallee();

    auto begin = module.getOrInsertFunction("__tslang_gpu_launches_begin",
                                            llvm::FunctionType::get(voidType, {ptr, ptr}, false));
    auto end = module.getOrInsertFunction("__tslang_gpu_launches_end", llvm::FunctionType::get(voidType, {}, false));

    llvm::SmallPtrSet<llvm::Function *, 8> callers;
    for (auto user : run->users())
    {
        if (auto call = llvm::dyn_cast<llvm::CallInst>(user))
        {
            callers.insert(call->getFunction());
        }
    }

    for (auto function : callers)
    {
        LaunchRowCheck check;
        check.run = run;
        llvm::DominatorTree dominators(*function);
        llvm::LoopInfo loops(dominators);

        // loops of launches
        llvm::SmallVector<llvm::Loop *, 4> rows;
        for (auto loop : loops)
        {
            rowsOfLoop(loop, check, rows);
        }

        llvm::SmallPtrSet<llvm::BasicBlock *, 16> inRows;
        for (auto loop : rows)
        {
            for (auto block : loop->blocks())
            {
                inRows.insert(block);
            }

            auto preheader = llvm::InsertPreheaderForLoop(loop, &dominators, &loops, nullptr, false);
            if (preheader)
            {
                llvm::formDedicatedExitBlocks(loop, &dominators, &loops, nullptr, false);
            }

            if (!preheader || !loop->hasDedicatedExits())
            {
                continue;
            }

            llvm::SmallVector<llvm::BasicBlock *, 4> exits;
            loop->getUniqueExitBlocks(exits);
            llvm::CallInst::Create(begin, {alloc, release}, "", preheader->getTerminator()->getIterator());
            for (auto exit : exits)
            {
                llvm::CallInst::Create(end, {}, "", exit->getFirstInsertionPt());
            }
        }

        // launches one after another in a block: from the first to the last of each row of two or more
        for (auto &block : *function)
        {
            if (inRows.contains(&block))
            {
                continue;
            }

            llvm::Instruction *first = nullptr;
            llvm::Instruction *last = nullptr;
            int count = 0;
            llvm::SmallVector<std::pair<llvm::Instruction *, llvm::Instruction *>, 2> found;
            for (auto &inst : block)
            {
                if (check.isLaunch(inst))
                {
                    if (!first)
                    {
                        first = &inst;
                    }

                    last = &inst;
                    count++;
                    continue;
                }

                if (first && !check.allows(inst))
                {
                    if (count >= 2)
                    {
                        found.push_back({first, last});
                    }

                    first = last = nullptr;
                    count = 0;
                }
            }

            if (count >= 2)
            {
                found.push_back({first, last});
            }

            for (auto [from, to] : found)
            {
                llvm::CallInst::Create(begin, {alloc, release}, "", from->getIterator());
                llvm::CallInst::Create(end, {}, "", std::next(to->getIterator()));
            }
        }
    }
}

// -mm=rc's holds (MLIRGenImpl::mlirGenGpuHolds): `__tslang_gpu_hold.<types>(key, owner, tag)`, one declaration per
// type of key and owner, each the runtime's `__tslang_gpu_hold(ptr, ptr, ptr)`; -mm=own's keeps,
// `__tslang_gpu_keep.<type>(key)`, the runtime's `__tslang_gpu_keep(ptr)`
static void mergeGpuHolds(llvm::Module &module)
{
    llvm::SmallVector<llvm::Function *> typed;
    for (auto &function : module)
    {
        if (function.isDeclaration() &&
            (function.getName().starts_with("__tslang_gpu_hold.") || function.getName().starts_with("__tslang_gpu_keep.")))
        {
            typed.push_back(&function);
        }
    }

    if (typed.empty())
    {
        return;
    }

    auto &context = module.getContext();
    auto ptr = llvm::PointerType::getUnqual(context);
    auto hold = module.getOrInsertFunction(
        "__tslang_gpu_hold", llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr, ptr, ptr}, false));
    auto keep = module.getOrInsertFunction("__tslang_gpu_keep",
                                           llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr}, false));
    for (auto function : typed)
    {
        function->replaceAllUsesWith(function->getName().starts_with("__tslang_gpu_keep.") ? keep.getCallee()
                                                                                           : hold.getCallee());
        function->eraseFromParent();
    }
}

// -mm=own: a batch keeps on the GPU each array its launches give it, with no reference (__tslang_gpu_keep). So in a
// module that keeps arrays, own's free of a block (the module's `__tslang_free_block`) first tells the runtime
// (`__tslang_gpu_freeing`), which forgets an array the batch has before its memory goes (GpuRuntime.c). The host's
// code only: the device module was made before this.
static void hookOwnFreesForBatches(llvm::Module &module, bool owned)
{
    auto keep = module.getFunction("__tslang_gpu_keep");
    auto freeBlock = module.getFunction("__tslang_free_block");
    if (!owned || !keep || keep->use_empty() || !freeBlock || freeBlock->isDeclaration() || freeBlock->arg_size() != 1)
    {
        return;
    }

    auto &context = module.getContext();
    auto freeing = module.getOrInsertFunction(
        "__tslang_gpu_freeing",
        llvm::FunctionType::get(llvm::Type::getVoidTy(context), {llvm::PointerType::getUnqual(context)}, false));
    auto &entry = freeBlock->getEntryBlock();
    llvm::IRBuilder<> builder(&entry, entry.getFirstInsertionPt());
    builder.CreateCall(freeing, {freeBlock->getArg(0)});
}

llvm::Error outlineGpuKernels(llvm::Module &module, const std::vector<std::string> &gpuArchs, bool refCounted,
                              bool owned, llvm::raw_ostream &messages)
{
    mergeGpuHolds(module);
    passCollectorToBatches(module, refCounted);
    lowerTypedArrayViews(module);
    if (auto error = lowerNpuArrayStubs(module, refCounted))
    {
        return error;
    }
    lowerLocalArrays(module);

    std::vector<LaunchStub> stubs;
    GpuArrayFields arrayFields;
    for (auto &function : module)
    {
        auto name = function.getName();
        auto reduce = name.starts_with(REDUCE_STUB_PREFIX);
        // gpuMin's and gpuMax's: __tslang_gpu_reduce_min| and _max|
        int reduceOp = reduceSum;
        if (name.starts_with("__tslang_gpu_reduce_min|") || name.starts_with("__tslang_gpu_reduce_max|"))
        {
            reduce = true;
            reduceOp = name.starts_with("__tslang_gpu_reduce_min|") ? reduceMin : reduceMax;
        }
        // __tslang_gpu_launch|, and on a grid __tslang_gpu_launch2| and __tslang_gpu_launch3|
        unsigned dimensions = 1;
        size_t prefixLength = !reduce                ? sizeof(STUB_PREFIX) - 1
                              : reduceOp == reduceSum ? sizeof(REDUCE_STUB_PREFIX) - 1
                                                      : sizeof("__tslang_gpu_reduce_min|") - 1;
        if (name.starts_with("__tslang_gpu_launch2|") || name.starts_with("__tslang_gpu_launch3|"))
        {
            dimensions = name[sizeof("__tslang_gpu_launch") - 1] - '0';
            prefixLength = sizeof("__tslang_gpu_launch2|") - 1;
        }
        else if (!(reduce || name.starts_with(STUB_PREFIX)))
        {
            continue;
        }

        if (!function.isDeclaration())
        {
            continue;
        }

        auto [kernelName, kindsAndClasses] = name.drop_front(prefixLength).rsplit('|');
        // after the kinds, the array fields of the classes the launch's objects have: `;<class>=<offset>:<element
        // size>/...`
        llvm::SmallVector<llvm::StringRef> classes;
        // (empty parts kept: the kinds are the first, empty for a kernel of no arguments)
        kindsAndClasses.split(classes, ';');
        auto kindsText = classes.front();
        for (auto classText : llvm::drop_begin(classes))
        {
            if (classText.empty())
            {
                continue;
            }

            auto [className, fieldsText] = classText.rsplit('=');
            llvm::SmallVector<llvm::StringRef> fields;
            fieldsText.split(fields, '/', -1, false);
            for (auto field : fields)
            {
                auto [offsetText, sizeText] = field.split(':');
                uint32_t offset = 0, elementSize = 0;
                if (offsetText.getAsInteger(10, offset) || sizeText.getAsInteger(10, elementSize))
                {
                    return makeError("bad launch stub " + name);
                }

                arrayFields[className.str()][offset] = elementSize;
            }
        }

        LaunchStub stub{&function, kernelName.str(), {}, reduce, reduceOp, dimensions};
        llvm::SmallVector<llvm::StringRef> kinds;
        kindsText.split(kinds, ',', -1, false);
        for (auto kind : kinds)
        {
            int32_t value = 0;
            if (kind.getAsInteger(10, value))
            {
                return makeError("bad launch stub " + name);
            }

            stub.kinds.push_back(value);
        }

        // the kernel is the launch's first argument (by name it may not be there: the JIT's private functions
        // are inlined and dropped unless something refers to them)
        llvm::Function *kernel = nullptr;
        for (auto user : function.users())
        {
            if (auto call = llvm::dyn_cast<llvm::CallBase>(user); call && call->arg_size() > 0)
            {
                kernel = llvm::dyn_cast<llvm::Function>(call->getArgOperand(0)->stripPointerCasts());
                break;
            }
        }

        if (function.use_empty())
        {
            continue;
        }

        if (!kernel || kernel->isDeclaration())
        {
            return makeError("'" + kernelName + "' is not a function of this program");
        }

        if (!kernel->hasFnAttribute(KERNEL_ATTR))
        {
            return makeError("'" + kernelName + "' is not a @kernel function");
        }

        // (as MLIRGen says it, for a kernel it had generated before the launch)
        if (kernel->getFnAttribute("tslang.gpu_block").getValueAsString() == "?")
        {
            return makeError("'" + kernelName +
                             "' has a block that is not one: @kernel({ block: n }), { block: [x, y] } or { block: "
                             "[x, y, z] }, constants, 1024 threads at most (z 64 at most)");
        }

        auto shape = kernelBlock(kernel);
        if (shape.given && stub.reduce)
        {
            return makeError("gpuReduce runs '" + kernelName + "' in blocks of its own: give it no { block }");
        }

        if (shape.dimensions > 1 && shape.dimensions != stub.dimensions)
        {
            return makeError("'" + kernelName + "' has a block of " + llvm::Twine(shape.dimensions) +
                             " dimensions, which tiles a grid of as many");
        }

        stub.kernelName = kernel->getName().str();
        stub.block = shape;
        stubs.push_back(std::move(stub));
    }

    if (auto error = refuseBlockBuiltinsOnCpu(module))
    {
        return error;
    }

    if (stubs.empty())
    {
        stopBlockBuiltinsOnCpu(module);
        return lowerGpuArrayStubs(module, nullptr, nullptr, refCounted);
    }

    // every kernel; those gpuLaunch runs, with how many dimensions; those gpuReduce adds up (a kernel can be both)
    std::set<std::string> kernelNames;
    std::map<std::string, std::set<unsigned>> launchKernels;
    std::set<std::pair<std::string, int>> reduceKernels;
    for (auto &stub : stubs)
    {
        kernelNames.insert(stub.kernelName);
        if (stub.reduce)
            reduceKernels.insert({stub.kernelName, stub.reduceOp});
        else
            launchKernels[stub.kernelName].insert(stub.dimensions);
    }

    // the GPUs: as named (each one an error if it cannot be compiled for), or the defaults (each one left out
    // with a warning)
    auto explicitTargets = !gpuArchs.empty();
    std::vector<GpuTarget> targets;
    for (auto &arch : gpuArchs)
    {
        auto target = GpuTarget::parse(arch);
        if (!target)
        {
            return makeError("--gpu-arch: '" + arch + "' is not a GPU (sm_<n> for NVIDIA, gfx<n> for AMD, intel)");
        }

        if (!target->linked())
        {
            return makeError("--gpu-arch: '" + arch + "' needs LLVM's " + target->backend() +
                             " backend, which this tslang is built without");
        }

        targets.push_back(*target);
    }

    if (!explicitTargets)
    {
        targets = defaultTargets();
    }

    if (targets.empty())
    {
        return makeError("this tslang is built without any of LLVM's GPU backends (NVPTX, AMDGPU, SPIRV)");
    }

    auto prepared = prepareDeviceModule(module, kernelNames, arrayFields, refCounted, owned, messages);
    if (!prepared)
    {
        return prepared.takeError();
    }

    // the device module has them as they were; the program's own code stops at them
    stopBlockBuiltinsOnCpu(module);

    // gpuReduce's threads each add up a different number of indices, so they do not all reach a barrier
    for (auto &[kernelName, op] : reduceKernels)
    {
        if (reachesBarrier((*prepared)->getFunction(kernelName)))
        {
            return makeError(std::string(op == reduceSum ? "gpuReduce cannot add up '"
                                         : op == reduceMin ? "gpuMin cannot take the least of '"
                                                           : "gpuMax cannot take the greatest of '") +
                             kernelName +
                             "': it waits at gpuBarrier or uses a warp's builtins (gpuShuffle, gpuBallot, ...), "
                             "which every thread of a block has to reach (gpuLaunch it)");
        }
    }

    // a kernel that uses a warp's builtins has blocks of whole warps: of a block of 100, the last warp would be 4
    // threads, which a GPU runs as a warp of 32 with 28 lanes missing
    for (auto &[kernelName, dimensionsLaunched] : launchKernels)
    {
        auto kernel = (*prepared)->getFunction(kernelName);
        if (!kernel)
        {
            continue;
        }

        auto threads = kernelBlock(kernel).threads();
        if (threads % 32 == 0)
        {
            continue;
        }

        for (auto function : reachedFrom({kernel}))
        {
            for (auto &instruction : llvm::instructions(*function))
            {
                auto call = llvm::dyn_cast<llvm::CallBase>(&instruction);
                auto callee = call ? call->getCalledFunction() : nullptr;
                if (callee && callee->getName().starts_with(WARP_STUB_PREFIX))
                {
                    return makeError("'" + kernelName + "' uses " + warpBuiltinWhat(callee->getName()) +
                                     ", so its block is of whole warps, a multiple of 32 threads: not " +
                                     llvm::Twine(threads));
                }
            }
        }
    }

    // a call through a pointer that is left (a class's method is called as devirtualizeCalls made it): a function
    // value, the CPU's code
    for (auto &kernelName : kernelNames)
    {
        auto kernel = (*prepared)->getFunction(kernelName);
        if (!kernel)
        {
            continue;
        }

        for (auto function : reachedFrom({kernel}))
        {
            for (auto &instruction : llvm::instructions(*function))
            {
                auto call = llvm::dyn_cast<llvm::CallBase>(&instruction);
                if (call && call->isIndirectCall())
                {
                    return makeError("'" + kernelName +
                                     "' calls a function value (or a method of an interface): a kernel calls "
                                     "functions, and methods of classes (the CPU's function values are its own code, "
                                     "not on the GPU)");
                }
            }
        }
    }

    // an array the kernel never writes is not copied back from the GPU (GpuRuntime.c's GPU_ARRAY_READ_ONLY)
    // and one it writes at its index everywhere, reading none, is not copied to it (GPU_ARRAY_WRITES_ALL)
    auto uses = findArrayUses(**prepared, kernelNames);
    for (auto &stub : stubs)
    {
        // per argument after the kernel's first, which on a grid are its other indices too
        auto &arrays = uses[stub.kernelName];
        auto skip = stub.dimensions - 1;
        for (size_t k = 0; k < stub.kinds.size() && k + skip < arrays.size(); k++)
        {
            // (a class object's fields, and an array of them, always come back: GpuRuntime.c's GPU_OBJECT(S))
            if (stub.kinds[k] > 0 && !(stub.kinds[k] & 0x300000) && arrays[k + skip].readOnly)
            {
                stub.kinds[k] |= 0x10000;
            }

            // a launch of one index per thread covers its n; gpuReduce's threads take every index below its n too,
            // which the runtime finds in argv[1] (the count's slot, + 1, in bits 24-30); a grid of two dimensions
            // covers w * h, when the kernel's width parameter (its argv slot, + 1, there, with 0x800000) is the
            // grid's width, argv[0]
            auto elementSize = (uint64_t)(stub.kinds[k] & 0xffff);
            if (stub.kinds[k] > 0 && !(stub.kinds[k] & 0x340000))
            {
                if (stub.dimensions == 1 && arrays[k].writesEvery == elementSize)
                {
                    stub.kinds[k] |= stub.reduce ? 0x400000 | (2 << 24) : 0x400000;
                }
                else if (stub.dimensions == 2 && !stub.reduce && arrays[k + skip].gridWritesEvery == elementSize &&
                         arrays[k + skip].gridWidth + 1 < 128)
                {
                    // the kernel's parameter n is argv[n] on a grid: its extents take the slots of its indices
                    stub.kinds[k] |= 0x400000 | 0x800000 | (int32_t)((arrays[k + skip].gridWidth + 1) << 24);
                }
            }

            // an array of class objects holds the GPU's pointers to its copies, which do not come back: the kernel
            // changes the objects' fields, not which objects the array holds
            if (stub.kinds[k] > 0 && (stub.kinds[k] & 0x100000) && !arrays[k + skip].readOnly)
            {
                return makeError("'" + stub.kernelName +
                                 "' stores into an array of class objects (`a[i] = ...`): a kernel changes the "
                                 "objects' fields (`a[i].x = ...`), not which objects the array holds");
            }
        }
    }

    struct Image
    {
        GpuTarget target;
        std::string code;
    };

    std::vector<Image> images;
    for (auto &target : targets)
    {
        auto code = compileForTarget(**prepared, launchKernels, reduceKernels, target);
        if (!code)
        {
            if (explicitTargets)
            {
                return code.takeError();
            }

            llvm::WithColor::warning(messages, "tslang")
                << "the kernels are not compiled for " << target.arch << ": " << llvm::toString(code.takeError())
                << "\n";
            continue;
        }

        images.push_back({target, std::move(*code)});
    }

    if (images.empty())
    {
        return makeError("the kernels could not be compiled for any GPU");
    }

    // the host: the images, and the launches
    auto &context = module.getContext();
    auto i32 = llvm::Type::getInt32Ty(context);
    auto i64 = llvm::Type::getInt64Ty(context);
    auto ptr = llvm::PointerType::getUnqual(context);
    auto launchType =
        llvm::FunctionType::get(llvm::Type::getVoidTy(context), {ptr, i32, ptr, i32, i32, ptr, ptr, ptr}, false);
    auto launch = module.getOrInsertFunction("__tslang_gpu_run", launchType);

    // TsGpuImage (GpuRuntime.c): { i32 kind, ptr arch, ptr code, i64 size }
    auto imageType = llvm::StructType::get(context, {i32, ptr, ptr, i64});
    std::vector<llvm::Constant *> imageConstants;
    for (auto &image : images)
    {
        auto archConstant = llvm::ConstantDataArray::getString(context, image.target.arch, true);
        auto archGlobal = new llvm::GlobalVariable(module, archConstant->getType(), true,
                                                   llvm::GlobalValue::PrivateLinkage, archConstant, ".gpu.arch");
        // NUL-terminated as well, which PTX, read as a C string, needs
        auto codeConstant = llvm::ConstantDataArray::getString(context, image.code, true);
        auto codeGlobal = new llvm::GlobalVariable(module, codeConstant->getType(), true,
                                                   llvm::GlobalValue::PrivateLinkage, codeConstant, ".gpu.code");
        // a code object is an ELF image the loader reads in place
        codeGlobal->setAlignment(llvm::Align(16));
        imageConstants.push_back(llvm::ConstantStruct::get(
            imageType, {llvm::ConstantInt::get(i32, image.target.kind), archGlobal, codeGlobal,
                        llvm::ConstantInt::get(i64, image.code.size())}));
    }

    auto imagesType = llvm::ArrayType::get(imageType, imageConstants.size());
    auto imagesGlobal = new llvm::GlobalVariable(module, imagesType, true, llvm::GlobalValue::PrivateLinkage,
                                                 llvm::ConstantArray::get(imagesType, imageConstants), ".gpu.images");
    auto imageCount = llvm::ConstantInt::get(i32, imageConstants.size());
    if (auto error = lowerGpuArrayStubs(module, imagesGlobal, imageCount, refCounted))
    {
        return error;
    }

    // print in a kernel: the runtime replays the GPU's records through this, given before a launch
    auto printReplay = makePrintReplay(module);
    auto printTo = printReplay ? module.getOrInsertFunction("__tslang_gpu_print_to",
                                                            llvm::FunctionType::get(llvm::Type::getVoidTy(context),
                                                                                    {ptr}, false))
                               : llvm::FunctionCallee();

    // a method a subclass overrides, called in a kernel: the runtime is given the CPU's vtables it chooses by
    auto vtablesHost = module.getNamedGlobal(VTABLES_HOST);
    uint64_t vtablesCount = vtablesHost ? llvm::cast<llvm::ArrayType>(vtablesHost->getValueType())->getNumElements() : 0;
    auto vtablesTo = vtablesHost ? module.getOrInsertFunction("__tslang_gpu_vtables_to",
                                                              llvm::FunctionType::get(llvm::Type::getVoidTy(context),
                                                                                      {ptr, i32}, false))
                                 : llvm::FunctionCallee();

    for (auto &stub : stubs)
    {
        // whether the kernel prints, there or in what it calls
        llvm::Value *stubPrints = nullptr;
        if (printReplay)
        {
            auto prints = false;
            if (auto kernel = module.getFunction(stub.kernelName))
            {
                for (auto function : reachedFrom({kernel}))
                {
                    prints |= function->hasFnAttribute(PRINT_ATTR);
                }
            }

            stubPrints = prints ? (llvm::Value *)printReplay : llvm::ConstantPointerNull::get(ptr);
        }

        auto entryConstant = llvm::ConstantDataArray::getString(
            context,
            stub.reduce ? reduceEntryName(stub.kernelName, stub.reduceOp) : launchEntryName(stub.kernelName, stub.dimensions),
            true);
        auto entryGlobal = new llvm::GlobalVariable(module, entryConstant->getType(), true,
                                                    llvm::GlobalValue::PrivateLinkage, entryConstant, ".gpu.entry");
        auto argc = stub.kinds.size();
        // gpuReduce's entry takes the sums (an array the runtime copies in and back at the call) and n first
        auto valueType = stub.stub->getReturnType();
        llvm::SmallVector<int32_t> kinds;
        if (stub.reduce)
        {
            kinds.push_back((int32_t)(valueType->getPrimitiveSizeInBits() / 8) | arrayPerLaunch);
            kinds.push_back(0);
        }

        // a grid's entry takes its extents (i32s) first
        if (stub.dimensions > 1)
        {
            kinds.append(stub.dimensions, 0);
        }

        kinds.append(stub.kinds.begin(), stub.kinds.end());
        // the program's variables the kernel reads, their values at the launch
        auto variables = kernelVariables((*prepared)->getFunction(stub.kernelName));
        for (auto &name : variables)
        {
            auto hostVariable = module.getNamedGlobal(name);
            if (!hostVariable)
            {
                return makeError("a kernel reads the program's variable '" + name + "', which the program does not have");
            }

            kinds.push_back(kernelVariableKind(hostVariable->getValueType()));
        }

        // a kernel that calls Math.random: its launch's seed last, which the runtime gives
        if (reachesRandom((*prepared)->getFunction(stub.kernelName)))
        {
            kinds.push_back(GPU_ARG_SEED);
        }
        auto launchArgc = kinds.size();
        auto kindsConstant = llvm::ConstantDataArray::get(context, llvm::ArrayRef<int32_t>(kinds));
        auto kindsGlobal = new llvm::GlobalVariable(module, kindsConstant->getType(), true,
                                                    llvm::GlobalValue::PrivateLinkage, kindsConstant, ".gpu.kinds");

        for (auto user : llvm::make_early_inc_range(stub.stub->users()))
        {
            auto call = llvm::dyn_cast<llvm::CallBase>(user);
            // (kernel, n, args...), on a grid (kernel, w, h[, d], args...)
            auto argsFrom = 1 + stub.dimensions;
            if (!call || call->getCalledOperand() != stub.stub || call->arg_size() != argc + argsFrom)
            {
                return makeError("the launch of '" + stub.kernelName + "' is not a direct call");
            }

            // inside a try it is an invoke; the runtime throws nothing (it stops the program)
            if (auto invoke = llvm::dyn_cast<llvm::InvokeInst>(call))
            {
                call = llvm::changeToCall(invoke);
            }

            // the arguments, one int64 each, in a slot of the calling function's frame
            auto caller = call->getFunction();
            llvm::IRBuilder<> entryBuilder(&*caller->getEntryBlock().getFirstInsertionPt());
            auto argvType = llvm::ArrayType::get(i64, std::max<size_t>(launchArgc, 1));
            auto argv = entryBuilder.CreateAlloca(argvType, nullptr, ".gpu.argv");

            llvm::IRBuilder<> builder(call);
            auto count = builder.CreateSExtOrTrunc(call->getArgOperand(1), i32);
            size_t first = 0;
            llvm::SmallVector<llvm::Value *, 3> extents;
            if (stub.dimensions > 1)
            {
                // n = w * h (* d), and none if an extent is not above 0; the extents go to the entry first
                auto zero = llvm::ConstantInt::get(i32, 0);
                llvm::Value *positive = builder.getTrue();
                count = llvm::ConstantInt::get(i32, 1);
                for (unsigned dimension = 0; dimension < stub.dimensions; dimension++)
                {
                    auto extent = builder.CreateSExtOrTrunc(call->getArgOperand(1 + dimension), i32);
                    extents.push_back(extent);
                    positive = builder.CreateAnd(positive, builder.CreateICmpSGT(extent, zero));
                    count = builder.CreateMul(count, extent);
                    builder.CreateStore(builder.CreateSExt(extent, i64),
                                        builder.CreateConstInBoundsGEP2_32(argvType, argv, 0, dimension));
                }

                count = builder.CreateSelect(positive, count, zero);
                first = stub.dimensions;
            }

            llvm::Value *sums = nullptr;
            if (stub.reduce)
            {
                // the sums, zeroed, and an array header for them; then n
                auto sumsType = llvm::ArrayType::get(valueType, reduceSums);
                auto sumsAlloca = entryBuilder.CreateAlloca(sumsType, nullptr, ".gpu.sums");
                sums = sumsAlloca;
                auto headerType = llvm::StructType::get(context, {ptr, i64, i64});
                auto header = entryBuilder.CreateAlloca(headerType, nullptr, ".gpu.sums.header");
                if (stub.reduceOp == reduceSum)
                    builder.CreateMemSet(sums, builder.getInt8(0), module.getDataLayout().getTypeAllocSize(sumsType),
                                         sumsAlloca->getAlign());
                else
                    builder.CreateStore(
                        llvm::ConstantArray::get(sumsType, llvm::SmallVector<llvm::Constant *>(
                                                               reduceSums, reduceIdentity(valueType, stub.reduceOp))),
                        sums);
                builder.CreateStore(sums, builder.CreateStructGEP(headerType, header, 0));
                builder.CreateStore(llvm::ConstantInt::get(i64, reduceSums),
                                    builder.CreateStructGEP(headerType, header, 1));
                builder.CreateStore(llvm::ConstantInt::get(i64, reduceSums),
                                    builder.CreateStructGEP(headerType, header, 2));
                builder.CreateStore(builder.CreatePtrToInt(header, i64),
                                    builder.CreateConstInBoundsGEP2_32(argvType, argv, 0, 0));
                builder.CreateStore(builder.CreateSExt(count, i64),
                                    builder.CreateConstInBoundsGEP2_32(argvType, argv, 0, 1));
                first = 2;
            }

            for (size_t k = 0; k < argc; k++)
            {
                auto arg = call->getArgOperand(k + argsFrom);
                llvm::Value *slot;
                if (arg->getType()->isPointerTy())
                    slot = builder.CreatePtrToInt(arg, i64);
                else if (arg->getType()->isDoubleTy())
                    slot = builder.CreateBitCast(arg, i64);
                else if (arg->getType()->isFloatTy())
                    slot = builder.CreateZExt(builder.CreateBitCast(arg, i32), i64);
                else if (arg->getType()->isIntegerTy())
                    slot = builder.CreateSExtOrTrunc(arg, i64);
                else
                    return makeError("an argument of '" + stub.kernelName + "' is not a number or an array");

                builder.CreateStore(slot, builder.CreateConstInBoundsGEP2_32(argvType, argv, 0, first + k));
            }

            for (auto [position, name] : llvm::enumerate(variables))
            {
                auto hostVariable = module.getNamedGlobal(name);
                auto type = hostVariable->getValueType();
                auto value = builder.CreateLoad(type, hostVariable, name + ".at.launch");
                llvm::Value *slot;
                if (type->isDoubleTy())
                    slot = builder.CreateBitCast(value, i64);
                else if (type->isFloatTy())
                    slot = builder.CreateZExt(builder.CreateBitCast(value, i32), i64);
                else if (type->getIntegerBitWidth() == 1)
                    slot = builder.CreateZExt(value, i64);
                else
                    slot = builder.CreateSExtOrTrunc(value, i64);
                builder.CreateStore(slot, builder.CreateConstInBoundsGEP2_32(argvType, argv, 0, first + argc + position));
            }

            // gpuReduce: at most reduceThreads threads, and at least one, so that an empty sum is 0
            llvm::Value *threads = count;
            if (stub.reduce)
            {
                auto most = llvm::ConstantInt::get(i32, reduceThreads);
                auto one = llvm::ConstantInt::get(i32, 1);
                threads = builder.CreateSelect(builder.CreateICmpSLT(count, one), one,
                                               builder.CreateSelect(builder.CreateICmpSGT(count, most), most, count));
            }

            // a kernel's own block: { block x, y, z, blocks in x, y, z } for the runtime; the blocks cover the grid
            // in each dimension the block tiles (a block of one dimension covers the launch's n threads, as 256's
            // do); null for blocks of 256
            llvm::Value *shape = llvm::ConstantPointerNull::get(ptr);
            if (stub.block.given)
            {
                auto shapeType = llvm::ArrayType::get(i32, 6);
                auto shapeAlloca = entryBuilder.CreateAlloca(shapeType, nullptr, ".gpu.shape");
                auto tiled = stub.block.dimensions > 1;
                auto zero = llvm::ConstantInt::get(i32, 0);
                for (unsigned dimension = 0; dimension < 3; dimension++)
                {
                    auto size = llvm::ConstantInt::get(i32, stub.block.size[dimension]);
                    llvm::Value *covered = llvm::ConstantInt::get(i32, 1);
                    if (dimension == 0 || (tiled && dimension < stub.dimensions))
                    {
                        auto extent = tiled ? extents[dimension] : threads;
                        // ceil(extent / size), and none for an extent not above 0
                        covered = builder.CreateSelect(
                            builder.CreateICmpSGT(extent, zero),
                            builder.CreateUDiv(builder.CreateAdd(extent, llvm::ConstantInt::get(
                                                                             i32, stub.block.size[dimension] - 1)),
                                               size),
                            zero);
                    }

                    builder.CreateStore(size, builder.CreateConstInBoundsGEP2_32(shapeType, shapeAlloca, 0, dimension));
                    builder.CreateStore(covered,
                                        builder.CreateConstInBoundsGEP2_32(shapeType, shapeAlloca, 0, 3 + dimension));
                }

                shape = shapeAlloca;
            }

            if (stubPrints)
            {
                builder.CreateCall(printTo, {stubPrints});
            }

            // every launch's, not only those of class objects: an object a kernel makes has its class's vtable from
            // the module's table too (lowerKernelObjects), which the runtime writes once per module
            if (vtablesHost)
            {
                builder.CreateCall(vtablesTo, {vtablesHost, llvm::ConstantInt::get(i32, vtablesCount)});
            }

            builder.CreateCall(launch, {imagesGlobal, imageCount, entryGlobal, threads,
                                        llvm::ConstantInt::get(i32, launchArgc), kindsGlobal, argv, shape});
            if (!stub.reduce)
            {
                call->eraseFromParent();
                continue;
            }

            // the sum of the sums: a loop between the launch and what follows it
            auto before = call->getParent();
            auto after = before->splitBasicBlock(call, "gpu.reduce.done");
            auto loop = llvm::BasicBlock::Create(context, "gpu.reduce.sum", caller, after);
            before->getTerminator()->eraseFromParent();
            llvm::IRBuilder<>(before).CreateBr(loop);

            llvm::IRBuilder<> loopBuilder(loop);
            auto k = loopBuilder.CreatePHI(i32, 2, "k");
            auto total = loopBuilder.CreatePHI(valueType, 2, "total");
            k->addIncoming(llvm::ConstantInt::get(i32, 0), before);
            total->addIncoming(reduceIdentity(valueType, stub.reduceOp), before);
            auto element = loopBuilder.CreateLoad(valueType, loopBuilder.CreateGEP(valueType, sums, k));
            auto added = reduceCombine(loopBuilder, stub.reduceOp, total, element);
            auto next = loopBuilder.CreateAdd(k, llvm::ConstantInt::get(i32, 1));
            k->addIncoming(next, loop);
            total->addIncoming(added, loop);
            loopBuilder.CreateCondBr(loopBuilder.CreateICmpSLT(next, llvm::ConstantInt::get(i32, reduceSums)), loop,
                                     after);

            call->replaceAllUsesWith(added);
            call->eraseFromParent();
        }

        stub.stub->eraseFromParent();
    }

    hookOwnFreesForBatches(module, owned);
    keepLaunchRowsOnGpu(module);
    return llvm::Error::success();
}
