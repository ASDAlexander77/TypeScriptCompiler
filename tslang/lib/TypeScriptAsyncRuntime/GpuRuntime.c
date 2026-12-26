// tslang's gpuLaunch runtime: runs a kernel the compiler outlined (tslang/gpu.cpp) on whichever GPU the machine has.
//
// The program carries the kernels compiled for several GPUs, a table of images { kind, arch, code, size }:
//   kind 1  NVIDIA, through the CUDA driver API; the code is PTX (NUL-terminated)
//   kind 2  AMD, through HIP's module API; the code is a code object for one GPU or a family of them
//   kind 3  Intel, through Level Zero; the code is SPIR-V
// On the first launch from a table the drivers are tried in turn (CUDA, HIP, Level Zero, or the order
// TSLANG_GPU names, e.g. TSLANG_GPU=level-zero,cuda), and of a driver that starts, its images in the table's
// order: the first one the driver loads is the program's for good. Nothing is fatal while trying: a driver
// that is not installed, finds no GPU or loads none of its images says why, and only when none is left are
// the reasons printed and the program stopped. TSLANG_GPU_VERBOSE=1 prints the one chosen, TSLANG_GPU_PROFILE=1
// what each launch spends its time on. Inside gpuBatch(fn) the arrays stay on the GPU between launches (see
// gpuBatch below).
//
// No CUDA toolkit, HIP SDK or oneAPI is needed at build time: the driver library (nvcuda.dll / libcuda.so.1,
// amdhip64_*.dll / libamdhip64.so, ze_loader.dll / libze_loader.so.1) is loaded at run time and the few entry
// points used are looked up by name.
//
// Arguments are passed as one int64 slot each, described by `kinds`:
//   kinds[k] > 0   a tslang array (pointer to its { ptr data, i64 length, i64 capacity } header) whose elements
//                  are (kinds[k] & 0xffff) bytes: its data is copied to the device, a device header made for it,
//                  and the data copied back after the kernel ran, unless GPU_ARRAY_READ_ONLY (0x10000) says the
//                  kernel never writes it; GPU_ARRAY_PER_LAUNCH (0x20000): copied in and back at this launch even
//                  inside gpuBatch (gpuReduce's sums, on the caller's stack: another call's would have its address);
//                  GPU_ARRAY_DEVICE (0x40000): a GpuArray, the runtime's record of an array on the GPU (see GpuArray)
//                  GPU_ARRAY_WRITES_ALL (0x400000): the kernel writes every element it has a thread for and reads
//                  none, so with a thread for each it is not copied to the GPU; bits 24-30, when set, are an
//                  argv slot + 1: gpuReduce's count (the indices its threads cover), or with GPU_ARRAY_WRITES_GRID
//                  (0x800000) the kernel's width parameter, which must be the grid's width (argv[0])
//                  GPU_OBJECT (0x200000): a class object (a pointer to its fields, (kinds[k] & 0xffff) bytes);
//                  GPU_OBJECTS (0x100000): an array of them (its data the objects' pointers). Each object is copied
//                  to the GPU once however often the arguments name it, the arrays' pointers point at the copies,
//                  and the fields are copied back into the same objects after the kernel ran (GpuObjects)
//   kinds[k] == 0  an i32 scalar
//   kinds[k] == -1 an f64 scalar (its bits)
//   kinds[k] == -2 an i64 scalar
//   kinds[k] == -3 the launch's seed for Math.random (GPU_ARG_SEED), last: the runtime fills it, argv[k] unused
// The kernel itself is `kernelName(i32 n, args...)`, run on n threads (one per index), in blocks of 256 or of the
// kernel's own shape (the launch's `shape`).

#include <stdint.h>
#include <stdio.h>
#include "CountedBlock.h"
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <pthread.h>
#include <time.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define TSLANG_GPU_EXPORT
static void *gpuLoad(const char *name) { return (void *)LoadLibraryA(name); }
static void *gpuSym(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
static const char *cudaLibraries[] = {"nvcuda.dll", NULL};
static const char *hipLibraries[] = {"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll", NULL};
static const char *levelZeroLibraries[] = {"ze_loader.dll", NULL};
#else
#include <dlfcn.h>
#define TSLANG_GPU_EXPORT __attribute__((visibility("default")))
static void *gpuLoad(const char *name) { return dlopen(name, RTLD_NOW); }
static void *gpuSym(void *lib, const char *name) { return dlsym(lib, name); }
static const char *cudaLibraries[] = {"libcuda.so.1", NULL};
static const char *hipLibraries[] = {"libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so", NULL};
static const char *levelZeroLibraries[] = {"libze_loader.so.1", NULL};
#endif

typedef int GpuResult; // CUresult / hipError_t / ze_result_t: 0 is success
typedef unsigned long long GpuPtr;

enum
{
    GPU_KIND_CUDA = 1,
    GPU_KIND_HIP = 2,
    GPU_KIND_LEVEL_ZERO = 3
};

// an image of the program's kernels (gpu.cpp builds the table)
typedef struct
{
    int32_t kind;
    const char *arch;
    const void *code;
    int64_t size;
} TsGpuImage;

// what a launch needs of a driver
typedef struct
{
    const char *name;
    int ready;          // 0 = not tried, 1 = ok, -1 = not usable (reason says why)
    char reason[256];   // why it is not usable
    void *(*loadModule)(const void *code, size_t size, char *log, size_t logSize, GpuResult *result);
    GpuResult (*getFunction)(void **fn, void *module, const char *name);
    GpuResult (*alloc)(GpuPtr *ptr, size_t bytes);
    GpuResult (*free)(GpuPtr ptr);
    GpuResult (*toDevice)(GpuPtr dst, const void *src, size_t bytes);
    GpuResult (*toHost)(void *dst, GpuPtr src, size_t bytes);
    // params[k] points at argument k, which is sizes[k] bytes (CUDA and HIP read the sizes from the kernel)
    GpuResult (*launch)(void *fn, const unsigned *grid, const unsigned *block, int count, void **params, const size_t *sizes);
    GpuResult (*synchronize)(void);
    const char *(*errorText)(GpuResult result);
    GpuResult (*makeCurrent)(void); // before a launch from this thread (CUDA's context); may be NULL
    // where a module's global variable is on the GPU, and its bytes; NULL when the driver has no such entry point
    // (then a kernel's faults are not reported by name: gpuFaultWatch)
    GpuResult (*getGlobal)(void *module, const char *name, GpuPtr *ptr, size_t *bytes);
} GpuDriver;

static void gpuFail(GpuDriver *driver, const char *what, GpuResult r)
{
    const char *text = driver->errorText ? driver->errorText(r) : "";
    fprintf(stderr, "tslang gpu (%s): %s failed (%d %s)\n", driver->name, what, r, text ? text : "");
    exit(1);
}

#define GPU(driver, call, what)                                                                                        \
    do                                                                                                                 \
    {                                                                                                                  \
        GpuResult r_ = (call);                                                                                         \
        if (r_ != 0)                                                                                                   \
            gpuFail(driver, what, r_);                                                                                 \
    } while (0)

// a driver that cannot be used, and why
static GpuDriver *gpuUnusable(GpuDriver *driver, const char *reason, GpuResult r)
{
    driver->ready = -1;
    if (r != 0)
    {
        const char *text = driver->errorText ? driver->errorText(r) : NULL;
        snprintf(driver->reason, sizeof(driver->reason), "%s (%d%s%s)", reason, r, text && *text ? " " : "",
                 text ? text : "");
    }
    else
    {
        snprintf(driver->reason, sizeof(driver->reason), "%s", reason);
    }
    return NULL;
}

static void *gpuLoadFirst(const char **names)
{
    for (int i = 0; names[i]; i++)
    {
        void *lib = gpuLoad(names[i]);
        if (lib)
            return lib;
    }
    return NULL;
}

// looks the entry points up; the first missing one is the driver's reason
#define GPU_SYM(driver, lib, field, name)                                                                              \
    if (!(*(void **)&(field) = gpuSym((lib), (name))))                                                                \
    return gpuUnusable((driver), "the driver has no " name, 0)

// The GPU each driver opens: TSLANG_GPU's `cuda:1` (the driver's GPU 1, from 0), else -1, its first.
// TSLANG_GPU_LIST=1 prints the GPUs each driver tried finds, by those numbers.
static int gpuDeviceIndex[4] = {-1, -1, -1, -1};

static int gpuListDevices(void)
{
    return getenv("TSLANG_GPU_LIST") != NULL;
}

static int gpuDeviceWanted(int kind)
{
    return gpuDeviceIndex[kind] < 0 ? 0 : gpuDeviceIndex[kind];
}

// ---- large copies through page-locked memory (CUDA)
//
// A copy from the GPU into the program's own (pageable) memory runs at about 11 GB/s on an RTX 5080, where one
// into page-locked memory runs at 37: the driver copies through a small buffer of its own. So a large copy goes
// through two page-locked buffers of GPU_STAGE_CHUNK bytes here: while the GPU copies one piece into one buffer,
// the CPU copies the piece before it out of the other (about 15 GB/s, 1.4x). Copies to the GPU go the same way,
// the CPU filling one buffer while the GPU takes the other: a 16 MB array of a program goes in in 1.0 ms, where
// the driver's own way took 1.1 to 1.5, and a 128 MB one at 17 GB/s instead of 13. Below 4 MB the driver's way
// is as fast. The memory of the arrays themselves is not page-locked: registering it costs more than the copy,
// and the collector owns it. Copies from the GPU are queued on the GPU's queue (the default stream), behind the
// kernels before them. Copies to it go on a queue of their own (a stream that does not wait for the default one),
// so that one runs while a kernel launched before it still does (in gpuBatch, where launches do not wait for their
// kernels): that is safe as each goes to memory no kernel still queued uses (a launch's new copies; gpuWrite waits
// for the kernels first), and the copy is done before the launch that uses it is queued. TSLANG_GPU_STAGE=0 turns
// this off. Not for HIP: on an RX 7900 XTX its own copies of pageable memory are faster than these (a copy back of
// 320 MB in all: 28 ms, through these 37).
#define GPU_STAGE_CHUNK ((size_t)4 << 20)
#define GPU_STAGE_MIN ((size_t)4 << 20)

typedef struct
{
    GpuResult (*hostAlloc)(void **ptr, size_t bytes);
    GpuResult (*toHostAsync)(void *dst, GpuPtr src, size_t bytes);
    GpuResult (*toDeviceAsync)(GpuPtr dst, const void *src, size_t bytes);
    // the copies queued so far (to the device: `in`, on its own queue) finish before mark `slot` does
    GpuResult (*mark)(int slot, int in);
    GpuResult (*wait)(int slot, int in); // until mark `slot` is reached
    char *buffer;                  // 2 * GPU_STAGE_CHUNK
    int state;                     // 0 = not tried, 1 = ready, -1 = not usable (its functions or memory missing)
} GpuStaging;

static int gpuStaging(GpuStaging *staging)
{
    if (staging->state == 0)
    {
        const char *value = getenv("TSLANG_GPU_STAGE");
        staging->state = -1;
        if (!(value && value[0] == '0') && staging->hostAlloc &&
            staging->hostAlloc((void **)&staging->buffer, 2 * GPU_STAGE_CHUNK) == 0 && staging->buffer)
            staging->state = 1;
    }
    return staging->state > 0;
}

static GpuResult gpuStagedToHost(GpuStaging *staging, void *dst, GpuPtr src, size_t bytes)
{
    size_t count = (bytes + GPU_STAGE_CHUNK - 1) / GPU_STAGE_CHUNK;
    GpuResult r = staging->toHostAsync(staging->buffer, src, bytes < GPU_STAGE_CHUNK ? bytes : GPU_STAGE_CHUNK);
    if (r == 0)
        r = staging->mark(0, 0);
    for (size_t c = 0; r == 0 && c < count; c++)
    {
        int slot = (int)(c & 1);
        size_t offset = c * GPU_STAGE_CHUNK;
        size_t length = bytes - offset < GPU_STAGE_CHUNK ? bytes - offset : GPU_STAGE_CHUNK;
        // the next piece into the other buffer, which the CPU emptied in the round before
        if (c + 1 < count)
        {
            size_t next = offset + GPU_STAGE_CHUNK;
            size_t nextLength = bytes - next < GPU_STAGE_CHUNK ? bytes - next : GPU_STAGE_CHUNK;
            r = staging->toHostAsync(staging->buffer + (1 - slot) * GPU_STAGE_CHUNK, src + next, nextLength);
            if (r == 0)
                r = staging->mark(1 - slot, 0);
        }
        if (r == 0)
            r = staging->wait(slot, 0);
        if (r == 0)
            memcpy((char *)dst + offset, staging->buffer + slot * GPU_STAGE_CHUNK, length);
    }
    return r;
}

static GpuResult gpuStagedToDevice(GpuStaging *staging, GpuPtr dst, const void *src, size_t bytes)
{
    size_t count = (bytes + GPU_STAGE_CHUNK - 1) / GPU_STAGE_CHUNK;
    GpuResult r = 0;
    for (size_t c = 0; r == 0 && c < count; c++)
    {
        int slot = (int)(c & 1);
        size_t offset = c * GPU_STAGE_CHUNK;
        size_t length = bytes - offset < GPU_STAGE_CHUNK ? bytes - offset : GPU_STAGE_CHUNK;
        // the buffer's piece from two rounds before is on the GPU
        if (c >= 2)
            r = staging->wait(slot, 1);
        if (r == 0)
        {
            memcpy(staging->buffer + slot * GPU_STAGE_CHUNK, (const char *)src + offset, length);
            r = staging->toDeviceAsync(dst + offset, staging->buffer + slot * GPU_STAGE_CHUNK, length);
        }
        if (r == 0)
            r = staging->mark(slot, 1);
    }
    // the program may change its array once this returns
    for (int slot = 0; r == 0 && slot < 2 && (size_t)slot < count; slot++)
        r = staging->wait(slot, 1);
    return r;
}

// ---- NVIDIA: the CUDA driver API, the primary context of its GPU 0 (or TSLANG_GPU's)

static struct
{
    GpuResult (*cuInit)(unsigned);
    GpuResult (*cuDeviceGet)(int *, int);
    GpuResult (*cuDevicePrimaryCtxRetain)(void **, int);
    GpuResult (*cuCtxSetCurrent)(void *);
    GpuResult (*cuModuleLoadDataEx)(void **, const void *, unsigned, int *, void **);
    GpuResult (*cuModuleGetFunction)(void **, void *, const char *);
    GpuResult (*cuMemAlloc)(GpuPtr *, size_t);
    GpuResult (*cuMemFree)(GpuPtr);
    GpuResult (*cuMemcpyHtoD)(GpuPtr, const void *, size_t);
    GpuResult (*cuMemcpyDtoH)(void *, GpuPtr, size_t);
    GpuResult (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *,
                                void **, void **);
    GpuResult (*cuCtxSynchronize)(void);
    GpuResult (*cuGetErrorString)(GpuResult, const char **);
    GpuResult (*cuModuleGetGlobal)(GpuPtr *, size_t *, void *, const char *);
    GpuResult (*cuDeviceGetCount)(int *);
    GpuResult (*cuDeviceGetName)(char *, int, int);
    // optional: large copies through page-locked memory
    GpuResult (*cuMemAllocHost)(void **, size_t);
    GpuResult (*cuMemcpyHtoDAsync)(GpuPtr, const void *, size_t, void *);
    GpuResult (*cuMemcpyDtoHAsync)(void *, GpuPtr, size_t, void *);
    GpuResult (*cuEventCreate)(void **, unsigned);
    GpuResult (*cuEventRecord)(void *, void *);
    GpuResult (*cuEventSynchronize)(void *);
    GpuResult (*cuStreamCreate)(void **, unsigned);
    // optional: launches that repeat, replayed as a graph (cudaReplay)
    GpuResult (*cuGraphCreate)(void **, unsigned);
    GpuResult (*cuGraphAddKernelNode)(void **, void *, void *const *, size_t, const void *);
    GpuResult (*cuGraphInstantiate)(void **, void *, unsigned);
    GpuResult (*cuGraphExecKernelNodeSetParams)(void *, void *, const void *);
    GpuResult (*cuGraphLaunch)(void *, void *);
    GpuResult (*cuGraphDestroy)(void *);
    GpuResult (*cuGraphExecDestroy)(void *);
    void *events[4]; // copies from the GPU: 0 and 1; to it: 2 and 3
    void *copyStream; // copies to the GPU (NULL: the default stream)
    void *ctx;
} cu;

static void *cudaLoadModule(const void *code, size_t size, char *log, size_t logSize, GpuResult *result)
{
    (void)size; // PTX is read as a C string
    // the driver's JIT log says why PTX does not compile
    int options[] = {5 /*CU_JIT_ERROR_LOG_BUFFER*/, 6 /*CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES*/};
    void *values[] = {log, (void *)(uintptr_t)logSize};
    void *module = NULL;
    *result = cu.cuModuleLoadDataEx(&module, code, 2, options, values);
    return module;
}
static GpuResult cudaGetFunction(void **fn, void *module, const char *name) { return cu.cuModuleGetFunction(fn, module, name); }
static GpuResult cudaAlloc(GpuPtr *ptr, size_t bytes) { return cu.cuMemAlloc(ptr, bytes); }

// ---- launches that repeat: CUDA graphs
//
// Starting a kernel costs the CPU 5 to 9 us, whatever the kernel does, and a program of small kernels spends most of its
// time on that (a language model's token is some 270 launches). CUDA starts any number of them at once as a graph, made
// of them beforehand. So the launches between two uses of the GPU of another kind (a copy, a wait, freeing memory) are
// remembered as a run, and a run seen twice before is held back the third time while it is the same, launch by launch,
// and started as one graph when its last launch comes. The same are the kernels, their blocks and their grids; the
// arguments may differ, and are changed in the graph.
//
// Nothing the program sees changes: every other use of the driver starts what is held back first (cudaRunEnds), in order,
// and so does a launch that is not the one expected. A run ends as well after CUDA_RUN_MAX launches, so that the GPU
// works on one graph while the CPU goes through the launches of the next (a language model's token took 2.4 to 2.9 ms as
// one graph of 273, and 2.2 as graphs of 64; 2.8 with none), and where the program did something else for a while
// (CUDA_RUN_PAUSE). TSLANG_GPU_GRAPHS=0 starts each launch by itself.
#define CUDA_RUN_MIN 8     // launches; a shorter run is not worth a graph
#define CUDA_RUN_MAX 64
#define CUDA_RUN_ARGS 24   // a launch with more arguments is not held back
#define CUDA_RUN_PAUSE 0.2 // ms
#define CUDA_RUNS 64       // remembered, the one used longest ago forgotten first

typedef struct
{
    void *fn;
    unsigned grid[3];
    unsigned block[3];
    int count;
    unsigned wide; // a bit for each argument of 8 bytes, not 4
    int64_t args[CUDA_RUN_ARGS];
} CudaLaunch;

typedef struct
{
    CudaLaunch *launches;
    int count;
    int seen;
    int pauses; // times on end the program stopped in the middle of it
    int noGraph;
    void *graph;
    void *exec;
    void **nodes;
    unsigned long long used;
} CudaRun;

// CUDA_KERNEL_NODE_PARAMS_v2
typedef struct
{
    void *fn;
    unsigned grid[3];
    unsigned block[3];
    unsigned sharedBytes;
    void **params;
    void **extra;
    void *kernel;
    void *ctx;
} CudaNode;

static double gpuNow(void);

static CudaRun cudaRuns[CUDA_RUNS];
static CudaLaunch *cudaNow; // the run being made
static int cudaNowCount;
static int cudaHeld;         // all of it is held back
static CudaRun *cudaFollows; // as it is so far this run
static double cudaLast;      // when the last launch was done
static unsigned long long cudaRunClock;
static long long cudaReplays, cudaReplayed;

#ifdef _WIN32
static SRWLOCK cudaRunLock = SRWLOCK_INIT;
static void cudaLock(void) { AcquireSRWLockExclusive(&cudaRunLock); }
static void cudaUnlock(void) { ReleaseSRWLockExclusive(&cudaRunLock); }
#else
static pthread_mutex_t cudaRunLock = PTHREAD_MUTEX_INITIALIZER;
static void cudaLock(void) { pthread_mutex_lock(&cudaRunLock); }
static void cudaUnlock(void) { pthread_mutex_unlock(&cudaRunLock); }
#endif

static int cudaGraphs(void)
{
    static int on = -1;
    if (on < 0)
    {
        const char *value = getenv("TSLANG_GPU_GRAPHS");
        on = !(value && strcmp(value, "0") == 0) && cu.cuGraphCreate && cu.cuGraphAddKernelNode && cu.cuGraphInstantiate &&
             cu.cuGraphExecKernelNodeSetParams && cu.cuGraphLaunch && cu.cuGraphDestroy && cu.cuGraphExecDestroy;
    }
    return on;
}

static int cudaSameKernel(const CudaLaunch *a, const CudaLaunch *b)
{
    return a->fn == b->fn && a->count == b->count && a->wide == b->wide && memcmp(a->grid, b->grid, sizeof(a->grid)) == 0 &&
           memcmp(a->block, b->block, sizeof(a->block)) == 0;
}

// the run starts with the launches made so far
static int cudaStartsSo(const CudaRun *run)
{
    if (run->count < cudaNowCount)
        return 0;
    // (from the last: runs that differ most often do so there)
    for (int i = cudaNowCount - 1; i >= 0; i--)
        if (!cudaSameKernel(&run->launches[i], &cudaNow[i]))
            return 0;
    return 1;
}

static GpuResult cudaStart(CudaLaunch *launch)
{
    void *params[CUDA_RUN_ARGS];
    for (int k = 0; k < launch->count; k++)
        params[k] = &launch->args[k];
    return cu.cuLaunchKernel(launch->fn, launch->grid[0], launch->grid[1], launch->grid[2], launch->block[0],
                             launch->block[1], launch->block[2], 0, NULL, params, NULL);
}

static void cudaNodeOf(CudaNode *node, void **params, CudaLaunch *launch)
{
    memset(node, 0, sizeof(*node));
    node->fn = launch->fn;
    memcpy(node->grid, launch->grid, sizeof(node->grid));
    memcpy(node->block, launch->block, sizeof(node->block));
    for (int k = 0; k < launch->count; k++)
        params[k] = &launch->args[k];
    node->params = params;
}

static void cudaForget(CudaRun *run)
{
    // (it may still be running)
    if (run->exec)
    {
        cu.cuCtxSynchronize();
        cu.cuGraphExecDestroy(run->exec);
    }
    if (run->graph)
        cu.cuGraphDestroy(run->graph);
    free(run->nodes);
    free(run->launches);
    memset(run, 0, sizeof(*run));
}

// the run's graph, of the launches held back; 0 when it cannot be made
static int cudaMakeGraph(CudaRun *run)
{
    void *params[CUDA_RUN_ARGS];
    CudaNode node;
    memcpy(run->launches, cudaNow, (size_t)run->count * sizeof(CudaLaunch));
    run->nodes = (void **)calloc((size_t)run->count, sizeof(void *));
    GpuResult r = run->nodes ? cu.cuGraphCreate(&run->graph, 0) : 1;
    // each after the one before it, as in the queue
    for (int i = 0; r == 0 && i < run->count; i++)
    {
        cudaNodeOf(&node, params, &run->launches[i]);
        r = cu.cuGraphAddKernelNode(&run->nodes[i], run->graph, i ? &run->nodes[i - 1] : NULL, i ? 1 : 0, &node);
    }
    if (r == 0)
        r = cu.cuGraphInstantiate(&run->exec, run->graph, 0);
    if (r == 0)
        return 1;
    run->noGraph = 1;
    if (run->graph)
        cu.cuGraphDestroy(run->graph);
    run->graph = run->exec = NULL;
    return 0;
}

// the launches held back, one by one
static GpuResult cudaStartHeld(void)
{
    GpuResult r = 0;
    for (int i = 0; r == 0 && cudaHeld && i < cudaNowCount; i++)
        r = cudaStart(&cudaNow[i]);
    cudaHeld = 0;
    return r;
}

// the launches held back, which are the whole of this run
static GpuResult cudaReplay(CudaRun *run)
{
    run->used = ++cudaRunClock;
    run->pauses = 0;
    if (!run->exec && !cudaMakeGraph(run))
        return cudaStartHeld();
    for (int i = 0; i < run->count; i++)
    {
        if (memcmp(run->launches[i].args, cudaNow[i].args, (size_t)cudaNow[i].count * sizeof(int64_t)) == 0)
            continue;
        void *params[CUDA_RUN_ARGS];
        CudaNode node;
        run->launches[i] = cudaNow[i];
        cudaNodeOf(&node, params, &run->launches[i]);
        // (a graph that is running keeps the arguments it was started with)
        if (cu.cuGraphExecKernelNodeSetParams(run->exec, run->nodes[i], &node) != 0)
        {
            run->noGraph = 1;
            return cudaStartHeld();
        }
    }
    cudaHeld = 0;
    cudaReplays++;
    cudaReplayed += run->count;
    return cu.cuGraphLaunch(run->exec, NULL);
}

static int cudaReady(const CudaRun *run) { return run->launches && run->seen >= 2 && !run->noGraph; }

// the run as it is so far is over, and what is held back of it started
static GpuResult cudaRunEnds(void)
{
    if (cudaNowCount == 0)
        return 0;
    GpuResult r = 0;
    CudaRun *same = NULL, *oldest = &cudaRuns[0];
    for (int i = 0; i < CUDA_RUNS; i++)
    {
        CudaRun *run = &cudaRuns[i];
        if (!same && run->launches && run->count == cudaNowCount && cudaStartsSo(run))
            same = run;
        if (run->used < oldest->used)
            oldest = run;
    }
    if (cudaHeld && same && cudaReady(same))
        r = cudaReplay(same);
    else
    {
        r = cudaStartHeld();
        if (same)
        {
            same->seen++;
            same->used = ++cudaRunClock;
        }
        else if (cudaNowCount >= CUDA_RUN_MIN)
        {
            cudaForget(oldest);
            oldest->launches = (CudaLaunch *)malloc((size_t)cudaNowCount * sizeof(CudaLaunch));
            if (oldest->launches)
            {
                memcpy(oldest->launches, cudaNow, (size_t)cudaNowCount * sizeof(CudaLaunch));
                oldest->count = cudaNowCount;
                oldest->seen = 1;
                oldest->used = ++cudaRunClock;
            }
        }
    }
    cudaNowCount = 0;
    cudaHeld = 0;
    cudaFollows = NULL;
    return r;
}

static GpuResult cudaRunEndsLocked(void)
{
    cudaLock();
    GpuResult r = cudaRunEnds();
    cudaUnlock();
    return r;
}

static GpuResult cudaRunLaunch(const CudaLaunch *launch)
{
    GpuResult r = 0;
    if (cudaNowCount > 0 && gpuNow() - cudaLast > CUDA_RUN_PAUSE)
    {
        // the GPU could have worked: a run that this happens to each time is not held back again (now and then it is only
        // the system that ran something else)
        if (cudaHeld && cudaFollows && ++cudaFollows->pauses >= 3)
            cudaFollows->noGraph = 1;
        if ((r = cudaRunEnds()) != 0)
            return r;
    }
    if (!cudaNow && !(cudaNow = (CudaLaunch *)malloc(CUDA_RUN_MAX * sizeof(CudaLaunch))))
    {
        CudaLaunch one = *launch;
        return cudaStart(&one);
    }
    cudaNow[cudaNowCount++] = *launch;

    if (cudaNowCount == 1 || cudaHeld)
    {
        // the longest of the runs that start so; when it ends sooner, cudaRunEnds finds the shorter one
        if (!cudaFollows || cudaFollows->count < cudaNowCount ||
            !cudaSameKernel(&cudaFollows->launches[cudaNowCount - 1], &cudaNow[cudaNowCount - 1]))
        {
            cudaFollows = NULL;
            for (int i = 0; i < CUDA_RUNS; i++)
                if (cudaReady(&cudaRuns[i]) && (!cudaFollows || cudaRuns[i].count > cudaFollows->count) &&
                    cudaStartsSo(&cudaRuns[i]))
                    cudaFollows = &cudaRuns[i];
        }
        if (cudaFollows)
        {
            cudaHeld = 1;
            if (cudaNowCount == cudaFollows->count)
            {
                r = cudaReplay(cudaFollows);
                cudaNowCount = 0;
                cudaFollows = NULL;
            }
            return r;
        }
        if (cudaHeld)
            r = cudaStartHeld(); // this one with them
        else
            r = cudaStart(&cudaNow[cudaNowCount - 1]);
    }
    else
        r = cudaStart(&cudaNow[cudaNowCount - 1]);
    if (r == 0 && cudaNowCount == CUDA_RUN_MAX)
        r = cudaRunEnds();
    return r;
}

static GpuResult cudaFree(GpuPtr ptr)
{
    GpuResult r = cudaRunEndsLocked();
    return r != 0 ? r : cu.cuMemFree(ptr);
}
static GpuResult cudaToHostAsync(void *dst, GpuPtr src, size_t bytes) { return cu.cuMemcpyDtoHAsync(dst, src, bytes, NULL); }
static GpuResult cudaToDeviceAsync(GpuPtr dst, const void *src, size_t bytes)
{
    return cu.cuMemcpyHtoDAsync(dst, src, bytes, cu.copyStream);
}
static GpuResult cudaMark(int slot, int in) { return cu.cuEventRecord(cu.events[2 * in + slot], in ? cu.copyStream : NULL); }
static GpuResult cudaWaitMark(int slot, int in) { return cu.cuEventSynchronize(cu.events[2 * in + slot]); }
// (hostAlloc is set by cudaInit when the driver has all of these)
static GpuStaging cudaStaging = {NULL, cudaToHostAsync, cudaToDeviceAsync, cudaMark, cudaWaitMark, NULL, 0};
static GpuResult cudaToDevice(GpuPtr dst, const void *src, size_t bytes)
{
    GpuResult r = cudaRunEndsLocked();
    if (r != 0)
        return r;
    if (bytes >= GPU_STAGE_MIN && gpuStaging(&cudaStaging))
        return gpuStagedToDevice(&cudaStaging, dst, src, bytes);
    return cu.cuMemcpyHtoD(dst, src, bytes);
}
static GpuResult cudaToHost(void *dst, GpuPtr src, size_t bytes)
{
    GpuResult r = cudaRunEndsLocked();
    if (r != 0)
        return r;
    if (bytes >= GPU_STAGE_MIN && gpuStaging(&cudaStaging))
        return gpuStagedToHost(&cudaStaging, dst, src, bytes);
    return cu.cuMemcpyDtoH(dst, src, bytes);
}
static GpuResult cudaLaunch(void *fn, const unsigned *grid, const unsigned *block, int count, void **params,
                             const size_t *sizes)
{
    if (cudaGraphs() && count <= CUDA_RUN_ARGS)
    {
        CudaLaunch launch = {0};
        launch.fn = fn;
        memcpy(launch.grid, grid, sizeof(launch.grid));
        memcpy(launch.block, block, sizeof(launch.block));
        launch.count = count;
        for (int k = 0; k < count; k++)
        {
            if (sizes[k] == 8)
                launch.wide |= 1u << k;
            memcpy(&launch.args[k], params[k], sizes[k]);
        }
        cudaLock();
        GpuResult r = cudaRunLaunch(&launch);
        cudaLast = gpuNow();
        cudaUnlock();
        return r;
    }
    GpuResult r = cudaRunEndsLocked();
    if (r != 0)
        return r;
    return cu.cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, NULL, params, NULL);
}
static GpuResult cudaSynchronize(void)
{
    GpuResult r = cudaRunEndsLocked();
    return r != 0 ? r : cu.cuCtxSynchronize();
}
static const char *cudaErrorText(GpuResult r)
{
    const char *text = "";
    if (cu.cuGetErrorString)
        cu.cuGetErrorString(r, &text);
    return text;
}
static GpuResult cudaMakeCurrent(void) { return cu.cuCtxSetCurrent(cu.ctx); }
static GpuResult cudaGetGlobal(void *module, const char *name, GpuPtr *ptr, size_t *bytes)
{
    return cu.cuModuleGetGlobal(ptr, bytes, module, name);
}

static GpuDriver cudaDriver = {"cuda", 0, "", cudaLoadModule, cudaGetFunction, cudaAlloc, cudaFree, cudaToDevice,
                               cudaToHost, cudaLaunch, cudaSynchronize, cudaErrorText, cudaMakeCurrent, NULL};

static GpuDriver *cudaInit(void)
{
    GpuDriver *driver = &cudaDriver;
    void *lib = gpuLoadFirst(cudaLibraries);
    if (!lib)
        return gpuUnusable(driver, "the NVIDIA driver (nvcuda) is not installed", 0);
    GPU_SYM(driver, lib, cu.cuInit, "cuInit");
    GPU_SYM(driver, lib, cu.cuDeviceGet, "cuDeviceGet");
    GPU_SYM(driver, lib, cu.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    GPU_SYM(driver, lib, cu.cuCtxSetCurrent, "cuCtxSetCurrent");
    GPU_SYM(driver, lib, cu.cuModuleLoadDataEx, "cuModuleLoadDataEx");
    GPU_SYM(driver, lib, cu.cuModuleGetFunction, "cuModuleGetFunction");
    GPU_SYM(driver, lib, cu.cuMemAlloc, "cuMemAlloc_v2");
    GPU_SYM(driver, lib, cu.cuMemFree, "cuMemFree_v2");
    GPU_SYM(driver, lib, cu.cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    GPU_SYM(driver, lib, cu.cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    GPU_SYM(driver, lib, cu.cuLaunchKernel, "cuLaunchKernel");
    GPU_SYM(driver, lib, cu.cuCtxSynchronize, "cuCtxSynchronize");
    GPU_SYM(driver, lib, cu.cuGetErrorString, "cuGetErrorString");
    // optional: without it the driver still runs kernels, only not reporting their faults by name
    if ((*(void **)&cu.cuModuleGetGlobal = gpuSym(lib, "cuModuleGetGlobal_v2")))
        driver->getGlobal = cudaGetGlobal;
    *(void **)&cu.cuDeviceGetCount = gpuSym(lib, "cuDeviceGetCount");
    *(void **)&cu.cuDeviceGetName = gpuSym(lib, "cuDeviceGetName");
    *(void **)&cu.cuMemAllocHost = gpuSym(lib, "cuMemAllocHost_v2");
    *(void **)&cu.cuMemcpyHtoDAsync = gpuSym(lib, "cuMemcpyHtoDAsync_v2");
    *(void **)&cu.cuMemcpyDtoHAsync = gpuSym(lib, "cuMemcpyDtoHAsync_v2");
    *(void **)&cu.cuEventCreate = gpuSym(lib, "cuEventCreate");
    *(void **)&cu.cuEventRecord = gpuSym(lib, "cuEventRecord");
    *(void **)&cu.cuEventSynchronize = gpuSym(lib, "cuEventSynchronize");
    *(void **)&cu.cuStreamCreate = gpuSym(lib, "cuStreamCreate");
    *(void **)&cu.cuGraphCreate = gpuSym(lib, "cuGraphCreate");
    *(void **)&cu.cuGraphAddKernelNode = gpuSym(lib, "cuGraphAddKernelNode_v2");
    *(void **)&cu.cuGraphInstantiate = gpuSym(lib, "cuGraphInstantiateWithFlags");
    if (!cu.cuGraphInstantiate)
        *(void **)&cu.cuGraphInstantiate = gpuSym(lib, "cuGraphInstantiate");
    *(void **)&cu.cuGraphExecKernelNodeSetParams = gpuSym(lib, "cuGraphExecKernelNodeSetParams_v2");
    *(void **)&cu.cuGraphLaunch = gpuSym(lib, "cuGraphLaunch");
    *(void **)&cu.cuGraphDestroy = gpuSym(lib, "cuGraphDestroy");
    *(void **)&cu.cuGraphExecDestroy = gpuSym(lib, "cuGraphExecDestroy");
    int dev;
    GpuResult r = cu.cuInit(0);
    if (r != 0)
        return gpuUnusable(driver, "cuInit failed: no NVIDIA GPU", r);
    int count = 0;
    if (cu.cuDeviceGetCount && cu.cuDeviceGetCount(&count) != 0)
        count = 0;
    if (gpuListDevices() && cu.cuDeviceGetName)
    {
        for (int i = 0; i < count; i++)
        {
            char name[256] = "";
            int device;
            if (cu.cuDeviceGet(&device, i) == 0)
                cu.cuDeviceGetName(name, (int)sizeof(name), device);
            fprintf(stderr, "tslang gpu: cuda:%d %s\n", i, name);
        }
    }
    int wanted = gpuDeviceWanted(GPU_KIND_CUDA);
    if (wanted > 0 && wanted >= count)
        return gpuUnusable(driver, "TSLANG_GPU names an NVIDIA GPU the driver does not find", 0);
    if ((r = cu.cuDeviceGet(&dev, wanted)) != 0)
        return gpuUnusable(driver, "no NVIDIA GPU", r);
    if ((r = cu.cuDevicePrimaryCtxRetain(&cu.ctx, dev)) != 0)
        return gpuUnusable(driver, "cuDevicePrimaryCtxRetain failed", r);
    if ((r = cu.cuCtxSetCurrent(cu.ctx)) != 0)
        return gpuUnusable(driver, "cuCtxSetCurrent failed", r);
    // CU_EVENT_DISABLE_TIMING
    if (cu.cuMemAllocHost && cu.cuMemcpyHtoDAsync && cu.cuMemcpyDtoHAsync && cu.cuEventCreate && cu.cuEventRecord &&
        cu.cuEventSynchronize && cu.cuEventCreate(&cu.events[0], 2) == 0 && cu.cuEventCreate(&cu.events[1], 2) == 0 &&
        cu.cuEventCreate(&cu.events[2], 2) == 0 && cu.cuEventCreate(&cu.events[3], 2) == 0)
    {
        cudaStaging.hostAlloc = cu.cuMemAllocHost;
        // CU_STREAM_NON_BLOCKING; without it, copies to the GPU wait for the kernels before them
        if (!cu.cuStreamCreate || cu.cuStreamCreate(&cu.copyStream, 1) != 0)
            cu.copyStream = NULL;
    }
    driver->ready = 1;
    return driver;
}

// ---- AMD: HIP's module API (the driver-API mirror of CUDA's), its GPU 0 (or TSLANG_GPU's)

static struct
{
    GpuResult (*hipInit)(unsigned);
    GpuResult (*hipSetDevice)(int);
    GpuResult (*hipModuleLoadData)(void **, const void *);
    GpuResult (*hipModuleGetFunction)(void **, void *, const char *);
    GpuResult (*hipMalloc)(void **, size_t);
    GpuResult (*hipFree)(void *);
    GpuResult (*hipMemcpyHtoD)(void *, const void *, size_t);
    GpuResult (*hipMemcpyDtoH)(void *, void *, size_t);
    GpuResult (*hipModuleLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                       void *, void **, void **);
    GpuResult (*hipDeviceSynchronize)(void);
    const char *(*hipGetErrorString)(GpuResult);
    GpuResult (*hipModuleGetGlobal)(void **, size_t *, void *, const char *);
    GpuResult (*hipGetDeviceCount)(int *);
    GpuResult (*hipDeviceGetName)(char *, int, int);
} hip;

static void *hipLoadModule(const void *code, size_t size, char *log, size_t logSize, GpuResult *result)
{
    (void)size;
    (void)log;
    (void)logSize;
    void *module = NULL;
    // a code object for another GPU is refused here (hipErrorNoBinaryForGpu), and the next image tried
    *result = hip.hipModuleLoadData(&module, code);
    return module;
}
static GpuResult hipGetFunction(void **fn, void *module, const char *name) { return hip.hipModuleGetFunction(fn, module, name); }
static GpuResult hipAlloc(GpuPtr *ptr, size_t bytes)
{
    void *p = NULL;
    GpuResult r = hip.hipMalloc(&p, bytes);
    *ptr = (GpuPtr)(uintptr_t)p;
    return r;
}
static GpuResult hipFreeBuffer(GpuPtr ptr) { return hip.hipFree((void *)(uintptr_t)ptr); }
static GpuResult hipToDevice(GpuPtr dst, const void *src, size_t bytes)
{
    return hip.hipMemcpyHtoD((void *)(uintptr_t)dst, src, bytes);
}
static GpuResult hipToHost(void *dst, GpuPtr src, size_t bytes)
{
    return hip.hipMemcpyDtoH(dst, (void *)(uintptr_t)src, bytes);
}
static GpuResult hipLaunch(void *fn, const unsigned *grid, const unsigned *block, int count, void **params,
                            const size_t *sizes)
{
    (void)count;
    (void)sizes;
    return hip.hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, NULL, params, NULL);
}
static GpuResult hipSynchronize(void) { return hip.hipDeviceSynchronize(); }
static const char *hipErrorText(GpuResult r) { return hip.hipGetErrorString ? hip.hipGetErrorString(r) : ""; }
static GpuResult hipMakeCurrent(void) { return hip.hipSetDevice(0); }
static GpuResult hipGetGlobal(void *module, const char *name, GpuPtr *ptr, size_t *bytes)
{
    void *p = NULL;
    GpuResult r = hip.hipModuleGetGlobal(&p, bytes, module, name);
    *ptr = (GpuPtr)(uintptr_t)p;
    return r;
}

static GpuDriver hipDriver = {"hip", 0, "", hipLoadModule, hipGetFunction, hipAlloc, hipFreeBuffer, hipToDevice,
                              hipToHost, hipLaunch, hipSynchronize, hipErrorText, hipMakeCurrent, NULL};

static GpuDriver *hipInitDriver(void)
{
    GpuDriver *driver = &hipDriver;
    void *lib = gpuLoadFirst(hipLibraries);
    if (!lib)
        return gpuUnusable(driver, "the AMD HIP runtime (amdhip64) is not installed", 0);
    GPU_SYM(driver, lib, hip.hipInit, "hipInit");
    GPU_SYM(driver, lib, hip.hipSetDevice, "hipSetDevice");
    GPU_SYM(driver, lib, hip.hipModuleLoadData, "hipModuleLoadData");
    GPU_SYM(driver, lib, hip.hipModuleGetFunction, "hipModuleGetFunction");
    GPU_SYM(driver, lib, hip.hipMalloc, "hipMalloc");
    GPU_SYM(driver, lib, hip.hipFree, "hipFree");
    GPU_SYM(driver, lib, hip.hipMemcpyHtoD, "hipMemcpyHtoD");
    GPU_SYM(driver, lib, hip.hipMemcpyDtoH, "hipMemcpyDtoH");
    GPU_SYM(driver, lib, hip.hipModuleLaunchKernel, "hipModuleLaunchKernel");
    GPU_SYM(driver, lib, hip.hipDeviceSynchronize, "hipDeviceSynchronize");
    GPU_SYM(driver, lib, hip.hipGetErrorString, "hipGetErrorString");
    if ((*(void **)&hip.hipModuleGetGlobal = gpuSym(lib, "hipModuleGetGlobal")))
        driver->getGlobal = hipGetGlobal;
    *(void **)&hip.hipGetDeviceCount = gpuSym(lib, "hipGetDeviceCount");
    *(void **)&hip.hipDeviceGetName = gpuSym(lib, "hipDeviceGetName");
    GpuResult r = hip.hipInit(0);
    if (r != 0)
        return gpuUnusable(driver, "hipInit failed: no AMD GPU", r);
    int count = 0;
    if (hip.hipGetDeviceCount && hip.hipGetDeviceCount(&count) != 0)
        count = 0;
    if (gpuListDevices() && hip.hipDeviceGetName)
    {
        for (int i = 0; i < count; i++)
        {
            char name[256] = "";
            hip.hipDeviceGetName(name, (int)sizeof(name), i);
            fprintf(stderr, "tslang gpu: hip:%d %s\n", i, name);
        }
    }
    int wanted = gpuDeviceWanted(GPU_KIND_HIP);
    if (wanted > 0 && wanted >= count)
        return gpuUnusable(driver, "TSLANG_GPU names an AMD GPU the driver does not find", 0);
    if ((r = hip.hipSetDevice(wanted)) != 0)
        return gpuUnusable(driver, "no AMD GPU", r);
    driver->ready = 1;
    return driver;
}

// ---- Intel: Level Zero, the first GPU device of the drivers the loader finds. Constants and layouts as in
// level-zero's include/ze_api.h (the loader's ABI, stable since 1.0)

#define ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES 0x3
#define ZE_STRUCTURE_TYPE_CONTEXT_DESC 0xd
#define ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC 0xe
#define ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC 0x15
#define ZE_STRUCTURE_TYPE_MODULE_DESC 0x1b
#define ZE_STRUCTURE_TYPE_KERNEL_DESC 0x1d
#define ZE_INIT_FLAG_GPU_ONLY 1
#define ZE_DEVICE_TYPE_GPU 1
#define ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS 2
#define ZE_MODULE_FORMAT_IL_SPIRV 0
#define ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE 2

typedef struct
{
    int stype;
    const void *pNext;
    uint32_t flags;
} ze_context_desc_t;

typedef struct
{
    int stype;
    const void *pNext;
    uint32_t ordinal;
    uint32_t index;
    uint32_t flags;
    int mode;
    int priority;
} ze_command_queue_desc_t;

typedef struct
{
    int stype;
    const void *pNext;
    uint32_t flags;
    uint32_t ordinal;
} ze_device_mem_alloc_desc_t;

typedef struct
{
    int stype;
    const void *pNext;
    int format;
    size_t inputSize;
    const uint8_t *pInputModule;
    const char *pBuildFlags;
    const void *pConstants;
} ze_module_desc_t;

typedef struct
{
    int stype;
    const void *pNext;
    uint32_t flags;
    const char *pKernelName;
} ze_kernel_desc_t;

typedef struct
{
    uint32_t groupCountX;
    uint32_t groupCountY;
    uint32_t groupCountZ;
} ze_group_count_t;

// ze_device_properties_t: only its head is read (stype, pNext, type); the driver fills the rest of the buffer
typedef struct
{
    int stype;
    void *pNext;
    int type;
    uint8_t rest[1024];
} ze_device_properties_head_t;

static struct
{
    GpuResult (*zeInit)(uint32_t);
    GpuResult (*zeDriverGet)(uint32_t *, void **);
    GpuResult (*zeDeviceGet)(void *, uint32_t *, void **);
    GpuResult (*zeDeviceGetProperties)(void *, ze_device_properties_head_t *);
    GpuResult (*zeContextCreate)(void *, const ze_context_desc_t *, void **);
    GpuResult (*zeCommandListCreateImmediate)(void *, void *, const ze_command_queue_desc_t *, void **);
    GpuResult (*zeMemAllocDevice)(void *, const ze_device_mem_alloc_desc_t *, size_t, size_t, void *, void **);
    GpuResult (*zeMemFree)(void *, void *);
    GpuResult (*zeCommandListAppendMemoryCopy)(void *, void *, const void *, size_t, void *, uint32_t, void **);
    GpuResult (*zeCommandListHostSynchronize)(void *, uint64_t);
    GpuResult (*zeModuleCreate)(void *, void *, const ze_module_desc_t *, void **, void **);
    GpuResult (*zeModuleBuildLogGetString)(void *, size_t *, char *);
    GpuResult (*zeModuleBuildLogDestroy)(void *);
    GpuResult (*zeKernelCreate)(void *, const ze_kernel_desc_t *, void **);
    GpuResult (*zeKernelSetGroupSize)(void *, uint32_t, uint32_t, uint32_t);
    GpuResult (*zeKernelSetArgumentValue)(void *, uint32_t, size_t, const void *);
    GpuResult (*zeKernelSetIndirectAccess)(void *, uint32_t);
    GpuResult (*zeCommandListAppendLaunchKernel)(void *, void *, const ze_group_count_t *, void *, uint32_t, void **);
    GpuResult (*zeCommandListAppendBarrier)(void *, void *, uint32_t, void **);
    GpuResult (*zeDriverGetLastErrorDescription)(void *, const char **); // since 1.6; may be missing
    GpuResult (*zeModuleGetGlobalPointer)(void *, const char *, size_t *, void **);
    void *driver;
    void *device;
    void *context;
    void *list;
    // one kernel object per (module, name)
    void *kernelModules[32];
    const char *kernelNames[32];
    void *kernels[32];
    int kernelCount;
} ze;

static void *levelZeroLoadModule(const void *code, size_t size, char *log, size_t logSize, GpuResult *result)
{
    // a float's sqrt and division correctly rounded, as on the CPU and the other GPUs (OpenCL allows 3 ulps)
    ze_module_desc_t desc = {ZE_STRUCTURE_TYPE_MODULE_DESC, NULL, ZE_MODULE_FORMAT_IL_SPIRV, size,
                             (const uint8_t *)code, "-cl-fp32-correctly-rounded-divide-sqrt", NULL};
    void *module = NULL;
    void *buildLog = NULL;
    *result = ze.zeModuleCreate(ze.context, ze.device, &desc, &module, &buildLog);
    if (buildLog)
    {
        // why the driver could not compile it (a GPU without fp64 for a kernel on number[], say)
        if (*result != 0)
        {
            size_t logLength = logSize;
            ze.zeModuleBuildLogGetString(buildLog, &logLength, log);
        }
        ze.zeModuleBuildLogDestroy(buildLog);
    }
    return module;
}
static GpuResult levelZeroGetFunction(void **fn, void *module, const char *name)
{
    for (int i = 0; i < ze.kernelCount; i++)
    {
        if (ze.kernelModules[i] == module && strcmp(ze.kernelNames[i], name) == 0)
        {
            *fn = ze.kernels[i];
            return 0;
        }
    }
    ze_kernel_desc_t desc = {ZE_STRUCTURE_TYPE_KERNEL_DESC, NULL, 0, name};
    GpuResult r = ze.zeKernelCreate(module, &desc, fn);
    if (r == 0 && ze.kernelCount < 32)
    {
        ze.kernelModules[ze.kernelCount] = module;
        ze.kernelNames[ze.kernelCount] = name;
        ze.kernels[ze.kernelCount++] = *fn;
    }
    return r;
}
static GpuResult levelZeroAlloc(GpuPtr *ptr, size_t bytes)
{
    ze_device_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, NULL, 0, 0};
    void *p = NULL;
    // 64-byte aligned, as CUDA's and HIP's are (256): gpuMatMul's kernels read rows that start 16-byte aligned in
    // wide loads
    GpuResult r = ze.zeMemAllocDevice(ze.context, &desc, bytes, 64, ze.device, &p);
    *ptr = (GpuPtr)(uintptr_t)p;
    return r;
}
// zeMemFree does not wait for a kernel still on the memory (cuMemFree and hipFree do): a GpuArray collected
// after a launch that was not waited for is freed only after it
static GpuResult levelZeroFree(GpuPtr ptr)
{
    GpuResult r = ze.zeCommandListHostSynchronize(ze.list, UINT64_MAX);
    return r != 0 ? r : ze.zeMemFree(ze.context, (void *)(uintptr_t)ptr);
}
static GpuResult levelZeroCopy(void *dst, const void *src, size_t bytes)
{
    GpuResult r = ze.zeCommandListAppendMemoryCopy(ze.list, dst, src, bytes, NULL, 0, NULL);
    return r != 0 ? r : ze.zeCommandListHostSynchronize(ze.list, UINT64_MAX);
}
static GpuResult levelZeroToDevice(GpuPtr dst, const void *src, size_t bytes)
{
    return levelZeroCopy((void *)(uintptr_t)dst, src, bytes);
}
static GpuResult levelZeroToHost(void *dst, GpuPtr src, size_t bytes)
{
    return levelZeroCopy(dst, (const void *)(uintptr_t)src, bytes);
}
static GpuResult levelZeroLaunch(void *fn, const unsigned *grid, const unsigned *block, int count, void **params,
                                 const size_t *sizes)
{
    GpuResult r = ze.zeKernelSetGroupSize(fn, block[0], block[1], block[2]);
    // an array's data is reached through its header, not passed itself: the driver has to keep every device
    // allocation where the kernel can reach it
    if (r == 0)
        r = ze.zeKernelSetIndirectAccess(fn, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE);
    for (int k = 0; r == 0 && k < count; k++)
        r = ze.zeKernelSetArgumentValue(fn, (uint32_t)k, sizes[k], params[k]);
    ze_group_count_t groups = {grid[0], grid[1], grid[2]};
    if (r == 0)
        r = ze.zeCommandListAppendLaunchKernel(ze.list, fn, &groups, NULL, 0, NULL);
    // the list runs its commands in any order unless told: what comes after the kernel (another kernel on its
    // arrays, a copy back) waits for it, as on a CUDA or HIP stream
    if (r == 0)
        r = ze.zeCommandListAppendBarrier(ze.list, NULL, 0, NULL);
    return r;
}
static GpuResult levelZeroSynchronize(void) { return ze.zeCommandListHostSynchronize(ze.list, UINT64_MAX); }
static const char *levelZeroErrorText(GpuResult r)
{
    (void)r;
    const char *text = "";
    if (ze.zeDriverGetLastErrorDescription && ze.driver)
        ze.zeDriverGetLastErrorDescription(ze.driver, &text);
    return text;
}

static GpuResult levelZeroGetGlobal(void *module, const char *name, GpuPtr *ptr, size_t *bytes)
{
    void *p = NULL;
    GpuResult r = ze.zeModuleGetGlobalPointer(module, name, bytes, &p);
    *ptr = (GpuPtr)(uintptr_t)p;
    return r;
}

static GpuDriver levelZeroDriver = {"level zero", 0, "", levelZeroLoadModule, levelZeroGetFunction,
                                    levelZeroAlloc, levelZeroFree, levelZeroToDevice, levelZeroToHost,
                                    levelZeroLaunch, levelZeroSynchronize, levelZeroErrorText, NULL, NULL};

static GpuDriver *levelZeroInit(void)
{
    GpuDriver *driver = &levelZeroDriver;
    void *lib = gpuLoadFirst(levelZeroLibraries);
    if (!lib)
        return gpuUnusable(driver, "the Level Zero loader (ze_loader, Intel's GPU driver) is not installed", 0);
    GPU_SYM(driver, lib, ze.zeInit, "zeInit");
    GPU_SYM(driver, lib, ze.zeDriverGet, "zeDriverGet");
    GPU_SYM(driver, lib, ze.zeDeviceGet, "zeDeviceGet");
    GPU_SYM(driver, lib, ze.zeDeviceGetProperties, "zeDeviceGetProperties");
    GPU_SYM(driver, lib, ze.zeContextCreate, "zeContextCreate");
    GPU_SYM(driver, lib, ze.zeCommandListCreateImmediate, "zeCommandListCreateImmediate");
    GPU_SYM(driver, lib, ze.zeMemAllocDevice, "zeMemAllocDevice");
    GPU_SYM(driver, lib, ze.zeMemFree, "zeMemFree");
    GPU_SYM(driver, lib, ze.zeCommandListAppendMemoryCopy, "zeCommandListAppendMemoryCopy");
    GPU_SYM(driver, lib, ze.zeCommandListHostSynchronize, "zeCommandListHostSynchronize");
    GPU_SYM(driver, lib, ze.zeModuleCreate, "zeModuleCreate");
    GPU_SYM(driver, lib, ze.zeModuleBuildLogGetString, "zeModuleBuildLogGetString");
    GPU_SYM(driver, lib, ze.zeModuleBuildLogDestroy, "zeModuleBuildLogDestroy");
    GPU_SYM(driver, lib, ze.zeKernelCreate, "zeKernelCreate");
    GPU_SYM(driver, lib, ze.zeKernelSetGroupSize, "zeKernelSetGroupSize");
    GPU_SYM(driver, lib, ze.zeKernelSetArgumentValue, "zeKernelSetArgumentValue");
    GPU_SYM(driver, lib, ze.zeKernelSetIndirectAccess, "zeKernelSetIndirectAccess");
    GPU_SYM(driver, lib, ze.zeCommandListAppendLaunchKernel, "zeCommandListAppendLaunchKernel");
    GPU_SYM(driver, lib, ze.zeCommandListAppendBarrier, "zeCommandListAppendBarrier");
    *(void **)&ze.zeDriverGetLastErrorDescription = gpuSym(lib, "zeDriverGetLastErrorDescription");
    if ((*(void **)&ze.zeModuleGetGlobalPointer = gpuSym(lib, "zeModuleGetGlobalPointer")))
        driver->getGlobal = levelZeroGetGlobal;

    // of all drivers' devices (zeInit(0): Level Zero's loader keeps the FIRST zeInit's flags for the process, and
    // GPU-only would hide the NPU from npuMatMul's NpuRuntime.c) the GPUs, numbered across the drivers: the first,
    // or TSLANG_GPU's
    void *gpus[16];
    void *gpuDrivers[16];
    int gpuCount = 0;
    if (ze.zeInit(0) == 0)
    {
        uint32_t driverCount = 0;
        ze.zeDriverGet(&driverCount, NULL);
        void *drivers[16];
        if (driverCount > 16)
            driverCount = 16;
        if (driverCount > 0 && ze.zeDriverGet(&driverCount, drivers) == 0)
        {
            for (uint32_t d = 0; d < driverCount && gpuCount < 16; d++)
            {
                uint32_t deviceCount = 0;
                ze.zeDeviceGet(drivers[d], &deviceCount, NULL);
                void *devices[16];
                if (deviceCount > 16)
                    deviceCount = 16;
                if (deviceCount == 0 || ze.zeDeviceGet(drivers[d], &deviceCount, devices) != 0)
                    continue;
                for (uint32_t i = 0; i < deviceCount && gpuCount < 16; i++)
                {
                    ze_device_properties_head_t properties;
                    memset(&properties, 0, sizeof(properties));
                    properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                    if (ze.zeDeviceGetProperties(devices[i], &properties) == 0 && properties.type == ZE_DEVICE_TYPE_GPU)
                    {
                        // ze_device_properties_t's name, char[256] at 112 (92 into rest)
                        if (gpuListDevices())
                            fprintf(stderr, "tslang gpu: level-zero:%d %.256s\n", gpuCount,
                                    (const char *)properties.rest + 92);
                        gpuDrivers[gpuCount] = drivers[d];
                        gpus[gpuCount++] = devices[i];
                    }
                }
            }
        }
    }

    if (gpuCount == 0)
        return gpuUnusable(driver, "no Intel GPU (Level Zero finds no GPU device)", 0);
    int wanted = gpuDeviceWanted(GPU_KIND_LEVEL_ZERO);
    if (wanted >= gpuCount)
        return gpuUnusable(driver, "TSLANG_GPU names an Intel GPU Level Zero does not find", 0);
    ze.driver = gpuDrivers[wanted];
    ze.device = gpus[wanted];

    ze_context_desc_t contextDesc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, NULL, 0};
    GpuResult r = ze.zeContextCreate(ze.driver, &contextDesc, &ze.context);
    if (r != 0)
        return gpuUnusable(driver, "zeContextCreate failed", r);
    ze_command_queue_desc_t queueDesc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, NULL, 0, 0, 0,
                                         ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, 0};
    if ((r = ze.zeCommandListCreateImmediate(ze.context, ze.device, &queueDesc, &ze.list)) != 0)
        return gpuUnusable(driver, "zeCommandListCreateImmediate failed", r);
    driver->ready = 1;
    return driver;
}

// ---- choosing the GPU

static GpuDriver *gpuDriverOf(int kind)
{
    switch (kind)
    {
    case GPU_KIND_CUDA:
        return &cudaDriver;
    case GPU_KIND_HIP:
        return &hipDriver;
    case GPU_KIND_LEVEL_ZERO:
        return &levelZeroDriver;
    default:
        return NULL;
    }
}

// the driver of that kind, started on its first use; NULL (with its reason) if it cannot be used
static GpuDriver *gpuStart(int kind)
{
    GpuDriver *driver = gpuDriverOf(kind);
    if (!driver || driver->ready < 0)
        return NULL;
    if (driver->ready > 0)
        return driver;
    switch (kind)
    {
    case GPU_KIND_CUDA:
        return cudaInit();
    case GPU_KIND_HIP:
        return hipInitDriver();
    default:
        return levelZeroInit();
    }
}

static int gpuKindOfName(const char *name, size_t length)
{
#define GPU_NAME_IS(text) (length == sizeof(text) - 1 && strncmp(name, text, length) == 0)
    if (GPU_NAME_IS("cuda") || GPU_NAME_IS("nvidia"))
        return GPU_KIND_CUDA;
    if (GPU_NAME_IS("hip") || GPU_NAME_IS("amd"))
        return GPU_KIND_HIP;
    if (GPU_NAME_IS("level-zero") || GPU_NAME_IS("levelzero") || GPU_NAME_IS("intel"))
        return GPU_KIND_LEVEL_ZERO;
#undef GPU_NAME_IS
    return 0;
}

// the drivers to try, in order: TSLANG_GPU's (each with its GPU's number: cuda:1), or CUDA, HIP, Level Zero
static int gpuDriverOrder(int *order)
{
    int count = 0;
    const char *names = getenv("TSLANG_GPU");
    if (names && *names)
    {
        while (*names && count < 3)
        {
            const char *end = strchr(names, ',');
            size_t length = end ? (size_t)(end - names) : strlen(names);
            // `cuda:1`: the driver's GPU 1
            const char *colon = memchr(names, ':', length);
            size_t nameLength = colon ? (size_t)(colon - names) : length;
            int kind = gpuKindOfName(names, nameLength);
            if (kind == 0)
            {
                fprintf(stderr, "tslang gpu: TSLANG_GPU names '%.*s', which is not cuda, hip or level-zero\n",
                        (int)nameLength, names);
                exit(1);
            }
            if (colon)
            {
                int index = 0;
                const char *digit = colon + 1;
                for (; digit < names + length && *digit >= '0' && *digit <= '9' && index < 1000; digit++)
                    index = index * 10 + (*digit - '0');
                if (digit == colon + 1 || digit != names + length)
                {
                    fprintf(stderr, "tslang gpu: TSLANG_GPU's '%.*s' does not end in the GPU's number (cuda:1)\n",
                            (int)length, names);
                    exit(1);
                }
                gpuDeviceIndex[kind] = index;
            }
            order[count++] = kind;
            names = end ? end + 1 : names + length;
        }
        return count;
    }
    order[0] = GPU_KIND_CUDA;
    order[1] = GPU_KIND_HIP;
    order[2] = GPU_KIND_LEVEL_ZERO;
    return 3;
}

// what a table of images was given: the driver and the module, chosen on its first launch
static struct
{
    const TsGpuImage *images;
    GpuDriver *driver;
    void *module;
} gpuChosen[16];
static int gpuChosenCount;

static void gpuAppend(char *text, size_t size, const char *line)
{
    size_t used = strlen(text);
    if (used + 1 < size)
        snprintf(text + used, size - used, "  %s\n", line);
}

// ---- a kernel's fault: a write or a read past an array's end
//
// On the GPU such a write is not made (there is no growing an array there) and such a read gives 0: the kernel
// records the first one in its module's global `__tslang_gpu_fault` (tslang/gpu.cpp's recordKernelFaults) and goes
// on. After the kernel has run, wherever the runtime waits for it, the record is read, and a fault stops the
// program, as the same write past the end does in a kernel called on the CPU. A read past the end, which the CPU
// does not check, is an error on the GPU too: it reads no array's element.
typedef struct
{
    int32_t flag;   // a fault is recorded: GPU_FAULT_WRITE, GPU_FAULT_READ, _DEEP or _STACK
    int32_t thread; // the GPU thread that made it (its x)
    int64_t index;  // the element written or read
    int64_t length; // the array's length
} GpuFault;

#define GPU_FAULT_GLOBAL "__tslang_gpu_fault"
#define GPU_FAULT_WRITE 1
#define GPU_FAULT_READ 2
// a call of a function that calls itself deeper than the kernel's copies of it (tslang/gpu.cpp's
// unrollKernelRecursion): the index is the depth
#define GPU_FAULT_DEEP 3
// a call of a function that calls itself, made a loop over a stack of its own (tslang/gpu.cpp's
// stackKernelRecursion), with the stack full; the record's index is the stack's depth in calls
#define GPU_FAULT_STACK 4

static struct
{
    GpuDriver *driver;
    GpuPtr record;
} gpuFaults[16];
static int gpuFaultCount;

// a kernel queued without waiting for it (gpuLaunched): the last one's name, and how many since the last wait
static const char *gpuQueuedKernel;
static int gpuQueuedCount;

static void gpuFaultWatch(GpuDriver *driver, void *module)
{
    GpuPtr record = 0;
    size_t bytes = 0;
    if (!driver->getGlobal || gpuFaultCount >= 16 ||
        driver->getGlobal(module, GPU_FAULT_GLOBAL, &record, &bytes) != 0 || !record || bytes < sizeof(GpuFault))
        return;
    gpuFaults[gpuFaultCount].driver = driver;
    gpuFaults[gpuFaultCount++].record = record;
}

// the program's name of a kernel's entry: __gpu_k, __gpu_k_2d, __gpu_reduce_k are k's
static void gpuKernelName(const char *entry, char *name, size_t size)
{
    const char *start = entry;
    if (strncmp(start, "__gpu_reduce_", 13) == 0)
        start += 13;
    else if (strncmp(start, "__gpu_", 6) == 0)
        start += 6;
    size_t length = strlen(start);
    if (length > 3 && start[length - 3] == '_' && (start[length - 2] == '2' || start[length - 2] == '3') &&
        start[length - 1] == 'd')
        length -= 3;
    snprintf(name, size, "%.*s", (int)length, start);
}

// After `driver` has run its kernels: 1 when one of them recorded a fault, said on stderr. `entry` is the kernel
// waited for, or NULL for those queued since the last wait.
static int gpuFaultReport(GpuDriver *driver, const char *entry)
{
    for (int i = 0; i < gpuFaultCount; i++)
    {
        GpuFault fault;
        if (gpuFaults[i].driver != driver || driver->toHost(&fault, gpuFaults[i].record, sizeof(fault)) != 0 ||
            !fault.flag)
            continue;

        char name[256];
        char which[512];
        if (!entry && gpuQueuedCount == 1)
            entry = gpuQueuedKernel;
        if (entry)
        {
            gpuKernelName(entry, name, sizeof(name));
            snprintf(which, sizeof(which), "the kernel '%s'", name);
        }
        else
        {
            gpuKernelName(gpuQueuedKernel ? gpuQueuedKernel : "?", name, sizeof(name));
            snprintf(which, sizeof(which),
                     "a kernel launched since the last wait (the last was '%s'; TSLANG_GPU_SYNC=1 says which)", name);
        }

        // what the program printed comes first
        fflush(stdout);
        if (fault.flag == GPU_FAULT_STACK)
            fprintf(stderr,
                    "tslang gpu: %s called a function that calls itself more than %lld calls deep, as deep as its "
                    "stack on the GPU goes (GPU thread %d)\n",
                    which, (long long)fault.index, fault.thread);
        else if (fault.flag == GPU_FAULT_DEEP)
            fprintf(stderr,
                    "tslang gpu: %s called a function that calls itself more than %lld calls deep, as deep as its "
                    "copies on the GPU go (GPU thread %d)\n",
                    which, (long long)fault.index, fault.thread);
        else
            fprintf(stderr, "tslang gpu: %s %s past the end of an array: element %lld of %lld (GPU thread %d)\n",
                    which, fault.flag == GPU_FAULT_READ ? "read" : "wrote", (long long)fault.index,
                    (long long)fault.length, fault.thread);
        fflush(stderr);
        return 1;
    }

    return 0;
}

// print in a kernel (tslang/gpu.cpp's recordPrints): the module's buffer of records, { i32 cursor, i32 dropped,
// i64 words[] }, each record { site + 1, its arguments, a word each }, replayed after the kernel through the
// program's function for it (__tslang_gpu_print_to, given before the launch), so that the lines are the CPU's own
#define GPU_PRINT_GLOBAL "__tslang_gpu_print"
typedef int32_t (*GpuPrintReplay)(int64_t site, const int64_t *words);
static GpuPrintReplay gpuPrintNext;

TSLANG_GPU_EXPORT void __tslang_gpu_print_to(void *replay)
{
    gpuPrintNext = (GpuPrintReplay)replay;
}

static void gpuPrintReplay(GpuDriver *driver, void *module, GpuPrintReplay replay, const char *entry)
{
    static struct
    {
        void *module;
        GpuPtr buffer;
        size_t bytes;
    } buffers[16];
    static int bufferCount;
    GpuPtr buffer = 0;
    size_t bytes = 0;
    for (int i = 0; i < bufferCount && !buffer; i++)
        if (buffers[i].module == module)
        {
            buffer = buffers[i].buffer;
            bytes = buffers[i].bytes;
        }
    if (!buffer)
    {
        if (!driver->getGlobal || driver->getGlobal(module, GPU_PRINT_GLOBAL, &buffer, &bytes) != 0 || !buffer ||
            bytes < 16)
            return;
        if (bufferCount < 16)
        {
            buffers[bufferCount].module = module;
            buffers[bufferCount].buffer = buffer;
            buffers[bufferCount++].bytes = bytes;
        }
    }

    int32_t header[2];
    GPU(driver, driver->toHost(header, buffer, sizeof(header)), "reading the kernel's prints");
    if (!header[0] && !header[1])
        return;
    size_t capacity = (bytes - sizeof(header)) / sizeof(int64_t);
    size_t used = (uint32_t)header[0] < capacity ? (size_t)(uint32_t)header[0] : capacity;
    int64_t *words = (int64_t *)malloc((used ? used : 1) * sizeof(int64_t));
    if (used)
        GPU(driver, driver->toHost(words, buffer + sizeof(header), used * sizeof(int64_t)),
            "reading the kernel's prints");
    for (size_t at = 0; at < used;)
    {
        // 0: the record that did not fit, and none after it
        int32_t taken = words[at] ? replay(words[at], words + at + 1) : -1;
        if (taken < 0)
            break;
        at += 1 + (size_t)taken;
    }
    free(words);
    fflush(stdout);
    if (header[1])
    {
        char name[256];
        gpuKernelName(entry ? entry : "?", name, sizeof(name));
        fprintf(stderr, "tslang gpu: %d prints of the kernel '%s' did not fit in its print buffer\n", header[1], name);
        fflush(stderr);
    }

    int32_t zero[2] = {0, 0};
    GPU(driver, driver->toDevice(buffer, zero, sizeof(zero)), "clearing the kernel's prints");
}

// The program's classes, for a launch of class objects (tslang/gpu.cpp's devirtualizeCalls; given by
// __tslang_gpu_vtables_to before it): each class's vtable, the first field of its objects, and its objects' bytes, so
// that an object is copied whole, as its own class has it (a Square in a Shape[] has its side), and the offsets of
// its fields that hold other objects (`next: Node`), which a launch follows: the objects they reach go to the GPU
// too. The first of them are the module's table, int64 each, that a method a subclass overrides is chosen by:
// written once per module.
#define GPU_VTABLES_GLOBAL "__tslang_gpu_vtables"
typedef struct
{
    const void *vtable;
    int64_t bytes;
    const uint32_t *pointers; // a field's offset; for an array (`verts: number[]`), its element's size in the top 16 bits
    int64_t pointerCount;
} GpuVtable;
#define GPU_FIELD_OFFSET(entry) ((entry) & 0xffffu)
#define GPU_FIELD_ARRAY(entry) ((entry) >> 16)
static const GpuVtable *gpuVtablesNext;
static int32_t gpuVtablesNextCount;

TSLANG_GPU_EXPORT void __tslang_gpu_vtables_to(const void *vtables, int32_t count)
{
    gpuVtablesNext = (const GpuVtable *)vtables;
    gpuVtablesNextCount = count;
}

// an object's class (NULL for one of no class of them: a string a field points at, say)
static const GpuVtable *gpuVtableOf(const GpuVtable *vtables, int32_t count, const char *object)
{
    if (!vtables || !object)
        return NULL;
    const void *vtable = *(const void *const *)object;
    for (int32_t i = 0; i < count; i++)
        if (vtables[i].vtable == vtable && vtable)
            return &vtables[i];
    return NULL;
}

static void gpuVtablesWrite(GpuDriver *driver, void *module, const GpuVtable *vtables, int32_t count)
{
    static void *written[16];
    static int writtenCount;
    for (int i = 0; i < writtenCount; i++)
        if (written[i] == module)
            return;
    GpuPtr table = 0;
    size_t bytes = 0;
    if (!driver->getGlobal || driver->getGlobal(module, GPU_VTABLES_GLOBAL, &table, &bytes) != 0 || !table)
        return;
    int64_t *addresses = (int64_t *)malloc((count ? count : 1) * sizeof(int64_t));
    for (int32_t i = 0; i < count; i++)
        addresses[i] = (int64_t)(intptr_t)vtables[i].vtable;
    size_t size = (size_t)count * sizeof(int64_t);
    GPU(driver, driver->toDevice(table, addresses, size < bytes ? size : bytes), "copying the classes' vtables");
    free(addresses);
    if (writtenCount < 16)
        written[writtenCount++] = module;
}

// the GPU a GpuArray was made on with no table of kernels
static GpuDriver *gpuArrayDriver = NULL;

static GpuDriver *gpuChoose(const TsGpuImage *images, int32_t imageCount, void **module)
{
    // No table: a GpuArray made in a file of the program that launches no kernel itself (#2535). The GPU the
    // program's kernels run on, when one of them was launched or an array made before; the first GPU there is
    // otherwise, in the order the kernels' GPU is chosen in.
    if (!images)
    {
        *module = NULL;
        if (gpuChosenCount > 0)
            return gpuChosen[0].driver;
        if (gpuArrayDriver)
            return gpuArrayDriver;

        char none[4096] = "";
        char why[512];
        int kinds[3];
        int kindCount = gpuDriverOrder(kinds);
        for (int o = 0; o < kindCount; o++)
        {
            GpuDriver *driver = gpuStart(kinds[o]);
            if (driver)
            {
                if (getenv("TSLANG_GPU_VERBOSE"))
                    fprintf(stderr, "tslang gpu: a GpuArray made on %s, before a kernel is launched\n", driver->name);
                gpuArrayDriver = driver;
                return driver;
            }

            snprintf(why, sizeof(why), "%s: %s", gpuDriverOf(kinds[o])->name, gpuDriverOf(kinds[o])->reason);
            gpuAppend(none, sizeof(none), why);
        }

        fprintf(stderr, "tslang gpu: no GPU here to make a GpuArray on\n%s", none);
        exit(1);
    }

    for (int i = 0; i < gpuChosenCount; i++)
    {
        if (gpuChosen[i].images == images)
        {
            *module = gpuChosen[i].module;
            return gpuChosen[i].driver;
        }
    }

    char reasons[4096] = "";
    char line[512];
    int order[3];
    int orderCount = gpuDriverOrder(order);
    // (the GPU a GpuArray was made on before any kernel is tried first: its arrays are what the kernels are given)
    for (int o = 1; gpuArrayDriver && o < orderCount; o++)
    {
        if (gpuDriverOf(order[o]) == gpuArrayDriver)
        {
            int kind = order[o];
            for (; o > 0; o--)
                order[o] = order[o - 1];
            order[0] = kind;
            break;
        }
    }
    for (int o = 0; o < orderCount; o++)
    {
        int kind = order[o];
        int images0 = 0;
        for (int i = 0; i < imageCount; i++)
            images0 += images[i].kind == kind;
        if (images0 == 0)
            continue;

        GpuDriver *driver = gpuStart(kind);
        if (!driver)
        {
            snprintf(line, sizeof(line), "%s: %s", gpuDriverOf(kind)->name, gpuDriverOf(kind)->reason);
            gpuAppend(reasons, sizeof(reasons), line);
            continue;
        }

        for (int i = 0; i < imageCount; i++)
        {
            if (images[i].kind != kind)
                continue;
            char log[8192] = {0};
            GpuResult r = 0;
            void *loaded = driver->loadModule(images[i].code, (size_t)images[i].size, log, sizeof(log), &r);
            if (r == 0)
            {
                if (getenv("TSLANG_GPU_VERBOSE"))
                    fprintf(stderr, "tslang gpu: running the kernels through %s (%s)\n", driver->name,
                            images[i].arch);
                gpuFaultWatch(driver, loaded);
                if (gpuChosenCount < 16)
                {
                    gpuChosen[gpuChosenCount].images = images;
                    gpuChosen[gpuChosenCount].driver = driver;
                    gpuChosen[gpuChosenCount++].module = loaded;
                }
                *module = loaded;
                return driver;
            }
            const char *text = driver->errorText ? driver->errorText(r) : "";
            snprintf(line, sizeof(line), "%s: the GPU does not load the %s code (%d %s)%s%.200s", driver->name,
                     images[i].arch, r, text ? text : "", log[0] ? ": " : "", log);
            gpuAppend(reasons, sizeof(reasons), line);
        }
    }

    fprintf(stderr, "tslang gpu: no GPU here runs the program's kernels, built for:");
    for (int i = 0; i < imageCount; i++)
        fprintf(stderr, " %s", images[i].arch);
    fprintf(stderr, "\n%s", reasons);
    exit(1);
}

// ---- the launch, the same for all three

typedef struct
{
    void *data;
    int64_t length;
    int64_t capacity;
} TsArray;

// an array argument's kind: its element size, and what the compiler found the kernel does with its elements
#define GPU_ARRAY_ELEMENT_SIZE(kind) ((kind) & 0xffff)
// the kernel never writes the elements: they are not copied back
#define GPU_ARRAY_READ_ONLY 0x10000
// never kept on the GPU by gpuBatch
#define GPU_ARRAY_PER_LAUNCH 0x20000
// a GpuArray (below): the argument is the runtime's record of an array that lives on the GPU
#define GPU_ARRAY_DEVICE 0x40000
// a typed array's view (MLIRGenImpl's mlirGenTypedArrayView): a header made for this launch, so gpuBatch keeps it by
// its elements, not by the header
#define GPU_ARRAY_VIEW 0x80000
// a class object's array: its data is the objects' pointers (GpuObjects)
#define GPU_OBJECTS 0x100000
// a class object (GpuObjects)
#define GPU_OBJECT 0x200000
// the kernel writes the element of its index of the array on every way through it and reads none (tslang/gpu.cpp's
// writesEveryElement): a launch of as many threads as it has elements, or more, writes them all, so it is not
// copied to the GPU first
#define GPU_ARRAY_WRITES_ALL 0x400000
// with it: the index is `y * w + x` on a grid of two dimensions, w the argument in GPU_ARRAY_WRITES_SLOT
#define GPU_ARRAY_WRITES_GRID 0x800000
// with it: an argv slot (gpuReduce's count, a grid's width parameter), or -1
#define GPU_ARRAY_WRITES_SLOT(kind) ((int)(((kind) >> 24) & 0x7f) - 1)

// TSLANG_GPU_PROFILE=1: a line for each launch and copy, and at the program's end what each kernel spent its time
// on, added up (gpuProfileSummary); TSLANG_GPU_PROFILE=summary, or TSLANG_GPU_VERBOSE=2: only the end's
static int gpuProfile(void)
{
    static int profile = -1;
    if (profile < 0)
    {
        const char *value = getenv("TSLANG_GPU_PROFILE");
        const char *verbose = getenv("TSLANG_GPU_VERBOSE");
        if (value && *value && strcmp(value, "0") != 0)
            profile = strcmp(value, "summary") == 0 ? 2 : 1;
        else
            profile = verbose && atoi(verbose) >= 2 ? 2 : 0;
    }
    return profile;
}

// a line for each launch and copy
static int gpuProfileLines(void)
{
    return gpuProfile() == 1;
}

// per kernel (by its entry's name, the program's constant), and per kind of copy outside launches
typedef struct
{
    const char *name;
    int launches;
    double start, in, kernel, out;
    double bytesIn, bytesOut;
} GpuProfileRow;

enum { GPU_PROFILE_ROWS = 256 };
static GpuProfileRow gpuProfileRows[GPU_PROFILE_ROWS];
static int gpuProfileRowCount;
static void gpuProfileSummary(void);

static void gpuProfileAdd(const char *name, double start, double in, double bytesIn, double kernel, double out,
                          double bytesOut)
{
    GpuProfileRow *row = NULL;
    for (int i = 0; i < gpuProfileRowCount && !row; i++)
        if (gpuProfileRows[i].name == name || strcmp(gpuProfileRows[i].name, name) == 0)
            row = &gpuProfileRows[i];
    if (!row)
    {
        // (past the table's end: the last row takes the rest)
        if (gpuProfileRowCount == GPU_PROFILE_ROWS)
        {
            row = &gpuProfileRows[GPU_PROFILE_ROWS - 1];
            row->name = "(others)";
        }
        else
        {
            static int atExit;
            if (!atExit)
            {
                atExit = 1;
                atexit(gpuProfileSummary);
            }
            row = &gpuProfileRows[gpuProfileRowCount++];
            memset(row, 0, sizeof(*row));
            row->name = name;
        }
    }
    row->launches++;
    row->start += start;
    row->in += in;
    row->bytesIn += bytesIn;
    row->kernel += kernel;
    row->out += out;
    row->bytesOut += bytesOut;
}

static void gpuKernelName(const char *entry, char *name, size_t size);

static double gpuProfileTotal(const GpuProfileRow *row)
{
    return row->start + row->in + row->kernel + row->out;
}

// at the program's end (an executable's exit, the JIT's __tslang_gpu_finish), once: each kernel's launches and the
// time they took, the most first, and the copies outside launches (gpuBatch's end, GpuArrays)
static void gpuProfileSummary(void)
{
    int count = gpuProfileRowCount;
    if (count == 0)
        return;
    gpuProfileRowCount = 0;
    int order[GPU_PROFILE_ROWS];
    for (int i = 0; i < count; i++)
    {
        int j = i;
        for (; j > 0 && gpuProfileTotal(&gpuProfileRows[order[j - 1]]) < gpuProfileTotal(&gpuProfileRows[i]); j--)
            order[j] = order[j - 1];
        order[j] = i;
    }

    fflush(stdout);
    fprintf(stderr, "tslang gpu: profile, in ms (MB copied)\n");
    fprintf(stderr, "  %-32s %8s %10s %20s %12s %20s\n", "kernel", "launches", "start", "in", "kernel", "out");
    GpuProfileRow total = {"total", 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i <= count; i++)
    {
        const GpuProfileRow *row = i < count ? &gpuProfileRows[order[i]] : &total;
        char name[128], launches[16], in[32], out[32];
        if (row->name[0] == '_')
            gpuKernelName(row->name, name, sizeof(name));
        else
            snprintf(name, sizeof(name), "%s", row->name);
        // an arrow kernel's: `_gpu_arrow_<where>`
        const char *shown = name;
        while (*shown == '_')
            shown++;
        snprintf(launches, sizeof(launches), i < count ? "%d" : "", row->launches);
        snprintf(in, sizeof(in), "%.3f (%.1f)", row->in, row->bytesIn / 1e6);
        snprintf(out, sizeof(out), "%.3f (%.1f)", row->out, row->bytesOut / 1e6);
        fprintf(stderr, "  %-32s %8s %10.3f %20s %12.3f %20s\n", shown, launches, row->start, in, row->kernel, out);
        total.start += row->start;
        total.in += row->in;
        total.kernel += row->kernel;
        total.out += row->out;
        total.bytesIn += row->bytesIn;
        total.bytesOut += row->bytesOut;
    }
    fflush(stderr);
}

static double gpuNow(void)
{
#ifdef _WIN32
    static LARGE_INTEGER frequency;
    LARGE_INTEGER counter;
    if (!frequency.QuadPart)
        QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)frequency.QuadPart;
#else
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec * 1000.0 + (double)now.tv_nsec / 1e6;
#endif
}

// ---- launches the GPU may still be running
//
// A launch whose arrays all stay on the GPU (GpuArrays, and arrays inside gpuBatch) has nothing to copy back or
// free, so it returns as soon as the GPU has the kernel: the CPU goes on while the GPU runs it, and the next
// launch queues behind it (one queue per GPU, run in order). The runtime waits for them (gpuWait) before anything
// that reads, writes or frees the GPU's memory from the CPU: a launch that copies arrays, gpuRead, gpuWrite,
// gpuFree, the end of a gpuBatch, and the end of the program, where an error a kernel ran into is still reported.
// TSLANG_GPU_SYNC=1 waits after every launch (a kernel's error then comes from its own launch), and so does
// TSLANG_GPU_PROFILE=1, which times each kernel.
static GpuDriver *gpuPending;

static int gpuSyncEachLaunch(void)
{
    static int sync = -1;
    if (sync < 0)
        sync = getenv("TSLANG_GPU_SYNC") != NULL || gpuProfile();
    return sync;
}

static void gpuWait(void)
{
    GpuDriver *driver = gpuPending;
    if (!driver)
        return;
    gpuPending = NULL;
    if (driver->makeCurrent)
        GPU(driver, driver->makeCurrent(), "making the GPU current");
    GPU(driver, driver->synchronize(), "running a kernel (an earlier launch's: TSLANG_GPU_SYNC=1 says which)");
    if (gpuFaultReport(driver, NULL))
        exit(1);
    gpuQueuedCount = 0;
}

// At the program's end: the launches still running finish, and an error of theirs is reported. 0, or 1 when a
// kernel failed (said on stderr). An executable runs it at exit (atexit, below); the JIT calls it when the
// program's main returns, as it ends its process with no exit handlers run (tslang/jit.cpp).
static int gpuFinish(void)
{
    GpuDriver *driver = gpuPending;
    if (!driver)
        return 0;
    gpuPending = NULL;
    GpuResult r = driver->makeCurrent ? driver->makeCurrent() : 0;
    if (r == 0)
        r = driver->synchronize();
    if (r == 0)
        return gpuFaultReport(driver, NULL);
    // what the program printed comes first
    fflush(stdout);
    const char *text = driver->errorText ? driver->errorText(r) : "";
    fprintf(stderr, "tslang gpu (%s): running a kernel failed (%d %s)\n", driver->name, r, text ? text : "");
    fflush(stderr);
    return 1;
}

TSLANG_GPU_EXPORT int __tslang_gpu_finish(void)
{
    int failed = gpuFinish();
    if (cudaReplays > 0 && getenv("TSLANG_GPU_VERBOSE"))
    {
        fflush(stdout);
        fprintf(stderr, "tslang gpu: %lld launches replayed as %lld graphs\n", cudaReplayed, cudaReplays);
        cudaReplays = cudaReplayed = 0;
    }
    gpuProfileSummary();
    return failed;
}

// (no exit() from inside exit's handlers)
static void gpuWaitAtExit(void)
{
    if (__tslang_gpu_finish() != 0)
    {
        fflush(NULL);
        _Exit(1);
    }
}

// gpuSync(): the kernels still running finish, and a fault one had stops the program (MLIRGenImpl's mlirGenGpuSync)
TSLANG_GPU_EXPORT void __tslang_gpu_sync(void)
{
    if (gpuFinish() != 0)
    {
        fflush(NULL);
        exit(1);
    }
}

static double gpuNow(void);

// gpuTime(fn)'s clock: milliseconds, steady
TSLANG_GPU_EXPORT double __tslang_gpu_clock(void)
{
    return gpuNow();
}

static void gpuLaunched(GpuDriver *driver, const char *entry)
{
    static int atExit;
    if (!atExit)
    {
        atExit = 1;
        atexit(gpuWaitAtExit);
    }
    // launches on another GPU than the pending ones': those are waited for first (one pending GPU at a time)
    if (gpuPending && gpuPending != driver)
        gpuWait();
    gpuPending = driver;
    gpuQueuedKernel = entry;
    gpuQueuedCount++;
}

// ---- device memory a launch is done with, kept for the next
//
// Allocating device memory and freeing it again costs more than the copy into it: a launch with a 16 MB array
// spent 1.2 ms on alloc, copy and free where the copy alone is 0.6 ms (an RTX 5080: new memory is mapped when it
// is first written). So the memory of a launch's copies (and a batch's, and the class objects') is not freed
// but kept here, by its size, and the next launch that needs as much takes it. Memory is given to the cache only
// once the kernels that used it are done, or queued before any later use of it (CUDA's, HIP's and Level Zero's
// queues run in order), so taking it again is safe. At most GPU_CACHE_BYTES are kept, the oldest freed first;
// an allocation the GPU has no room for gives the cache's memory back and tries again. A GpuArray's memory is
// not kept here: the program decides how long it lives. TSLANG_GPU_CACHE=0 turns the cache off.
#define GPU_CACHE_BYTES ((size_t)512 << 20)
#define GPU_CACHE_ENTRIES 64

typedef struct
{
    GpuDriver *driver;
    GpuPtr ptr;
    size_t bytes;
} GpuBuffer;

// what the cache holds, oldest first
static GpuBuffer gpuCache[GPU_CACHE_ENTRIES];
static int gpuCacheCount;
static size_t gpuCacheBytes;
// the memory given out, and how much each is (rounded up as allocated)
static GpuBuffer *gpuLive;
static int gpuLiveCount;
static int gpuLiveCapacity;

static int gpuCacheOn(void)
{
    static int on = -1;
    if (on < 0)
    {
        const char *value = getenv("TSLANG_GPU_CACHE");
        on = !(value && value[0] == '0');
    }
    return on;
}

// sizes rounded up so that one launch's memory fits the next one's of about the same size
static size_t gpuCacheRound(size_t bytes)
{
    if (bytes <= 4096)
        return (bytes + 255) & ~(size_t)255;
    return (bytes + 65535) & ~(size_t)65535;
}

static void gpuCacheDrop(int i)
{
    GpuBuffer *buffer = &gpuCache[i];
    if (buffer->driver->makeCurrent)
        buffer->driver->makeCurrent();
    buffer->driver->free(buffer->ptr);
    gpuCacheBytes -= buffer->bytes;
    memmove(&gpuCache[i], &gpuCache[i + 1], (size_t)(gpuCacheCount - i - 1) * sizeof(GpuBuffer));
    gpuCacheCount--;
}

// the cache's memory of a driver, back to it (for an allocation that found no room)
static int gpuCacheEmpty(GpuDriver *driver)
{
    int freed = 0;
    for (int i = gpuCacheCount - 1; i >= 0; i--)
        if (gpuCache[i].driver == driver)
        {
            gpuCacheDrop(i);
            freed++;
        }
    if (freed && driver->makeCurrent)
        driver->makeCurrent();
    return freed;
}

static GpuResult gpuAlloc(GpuDriver *driver, GpuPtr *ptr, size_t bytes)
{
    if (!gpuCacheOn())
        return driver->alloc(ptr, bytes);
    size_t rounded = gpuCacheRound(bytes);
    // the smallest the cache has that fits, and is not much bigger
    int best = -1;
    for (int i = 0; i < gpuCacheCount; i++)
    {
        GpuBuffer *buffer = &gpuCache[i];
        if (buffer->driver == driver && buffer->bytes >= rounded && buffer->bytes <= rounded + rounded / 4 &&
            (best < 0 || buffer->bytes < gpuCache[best].bytes))
            best = i;
    }
    GpuBuffer taken;
    if (best >= 0)
    {
        taken = gpuCache[best];
        gpuCacheBytes -= taken.bytes;
        memmove(&gpuCache[best], &gpuCache[best + 1], (size_t)(gpuCacheCount - best - 1) * sizeof(GpuBuffer));
        gpuCacheCount--;
    }
    else
    {
        GpuResult r = driver->alloc(&taken.ptr, rounded);
        if (r != 0 && gpuCacheEmpty(driver))
            r = driver->alloc(&taken.ptr, rounded);
        if (r != 0)
            return r;
        taken.driver = driver;
        taken.bytes = rounded;
    }
    if (gpuLiveCount == gpuLiveCapacity)
    {
        int capacity = gpuLiveCapacity ? gpuLiveCapacity * 2 : 64;
        GpuBuffer *grown = (GpuBuffer *)realloc(gpuLive, (size_t)capacity * sizeof(GpuBuffer));
        if (!grown)
        {
            fprintf(stderr, "tslang gpu: out of memory\n");
            exit(1);
        }
        gpuLive = grown;
        gpuLiveCapacity = capacity;
    }
    gpuLive[gpuLiveCount++] = taken;
    *ptr = taken.ptr;
    return 0;
}

static void gpuRelease(GpuDriver *driver, GpuPtr ptr)
{
    if (!ptr)
        return;
    if (!gpuCacheOn())
    {
        driver->free(ptr);
        return;
    }
    // the newest are the likeliest
    int i = gpuLiveCount - 1;
    while (i >= 0 && gpuLive[i].ptr != ptr)
        i--;
    if (i < 0)
    {
        driver->free(ptr);
        return;
    }
    GpuBuffer buffer = gpuLive[i];
    gpuLive[i] = gpuLive[--gpuLiveCount];
    if (buffer.bytes > GPU_CACHE_BYTES / 4)
    {
        driver->free(ptr);
        return;
    }
    while (gpuCacheCount > 0 && (gpuCacheCount == GPU_CACHE_ENTRIES || gpuCacheBytes + buffer.bytes > GPU_CACHE_BYTES))
        gpuCacheDrop(0);
    if (gpuCacheCount > 0 && driver->makeCurrent)
        driver->makeCurrent();
    gpuCache[gpuCacheCount++] = buffer;
    gpuCacheBytes += buffer.bytes;
}

// ---- gpuBatch: arrays that stay on the GPU between launches
//
// Inside gpuBatch(fn) (the compiler brackets fn with __tslang_gpu_batch_begin/end, the end on an exception's way
// out too), an array a launch hands the GPU is copied in once and stays: the next launch given the same array
// uses the GPU's copy, and the outermost end copies back the ones a kernel may have written and frees them all.
// The CPU is not to change those arrays inside the batch; one it resized (its storage moved, or its length
// changed) is found when it is next used and stops the program, as copying it back would write freed memory.
//
// The table of those arrays is the collector's to see: the program (gpu.cpp) hands __tslang_gpu_batch_begin the
// collector's allocator (GC_malloc_uncollectable, GC_free), and the table lives in that memory, which the
// collector scans but never frees. So an array the GPU holds stays alive until the batch ends, even one the
// program has stopped using (a temporary given to gpuLaunch in a loop): otherwise it could be collected, its
// address given to a new array that would then be taken for it, and the end of the batch would copy into freed
// memory. This runtime is not linked with the collector itself, which is why the program passes it in.

typedef struct
{
    TsArray *host;         // the array as the program has it (NULL for a typed array's view: GPU_ARRAY_VIEW)
    void *hostData;        // its storage and length when copied in (a view's: its first element, which keeps the
                           // typed array's store alive, as the collector takes a pointer into an object for it)
    int64_t length;
    size_t elementSize;
    GpuDriver *driver;
    GpuPtr data;           // the GPU's copy, and the header pointing at it
    GpuPtr header;
    int written;           // a kernel may have written it: it goes back at the end
    void *owner;           // -mm=rc: what the batch holds a reference to (the array, a view's typed array) ...
    void (*release)(void **slot); // ... and its type's release routine, called once the copy is back (GpuHold)
} GpuResident;

typedef void *(*GpuTableAlloc)(size_t);
typedef void (*GpuTableFree)(void *);

static int gpuBatchDepth;

// -mm=rc (__tslang_gpu_counted): no collector keeps what a batch holds alive, so the batch holds a reference to
// each array it keeps on the GPU, taken with its type's retain routine and given back with its release routine
// once the array is back (gpuResidentRelease), so the program does not free it, nor give its address to another
// array, while the GPU has it. The program says which before a launch (__tslang_gpu_hold): the value the kernel
// is given (`key`), what to hold (`owner`: the array, or the typed array a view is of) and the type tag of
// `owner`'s type, which points just past the type's descriptor record (Defines.h, TYPE_DESCR_*). An array the
// program said nothing of is copied in and back by its launch, as outside a batch. Class objects are copied by
// each launch under -mm=rc (gpuKeepingObjects): the CPU may put another object where one was, and the one it
// replaced is freed then; a launch of them has its arrays back from the batch first (gpuResidentEvict).
static int gpuCounted;

typedef struct
{
    int32_t kind;
    int32_t layout;
    void (*release)(void **slot);
    void (*retain)(void **slot);
    void *share;
    void *call;
    void *keys;
    int32_t textLength;
    int32_t word;
} GpuTypeRecord;

typedef struct
{
    const void *key;
    void *owner;
    const char *tag;
} GpuHold;

// -mm=rc: a kernel may change which object a field holds (`a.next = b`, `a.next = null`, `s.bodies[0] = x`). The
// GPU has no counts, so the copy back counts it: each field the copy back finds holding another object than before
// gives the new one a reference and the old one's back, with the routines of each object's own class (its type
// tag, by its vtable: __tslang_gpu_class, which the program calls before a launch of class objects for each of its
// classes whose objects a launch copies). All the new references first, then the old ones given back, once every
// object is back: `a.next = b; b.next = a` frees neither, and an object freed then has its new fields released.
// A field that holds an array (`verts: number[]`) is counted with its array type's routines, which the program gives
// for each class's array fields by their offsets (__tslang_gpu_field); one it gave none for stops the program.
typedef struct
{
    const void *vtable;
    const char *tag;
} GpuClassType;

static GpuClassType *gpuClassTypes;
static int gpuClassTypeCount;
static int gpuClassTypeCapacity;

TSLANG_GPU_EXPORT void __tslang_gpu_class(const void *vtable, const char *tag)
{
    if (!vtable || !tag)
        return;
    for (int i = 0; i < gpuClassTypeCount; i++)
        if (gpuClassTypes[i].vtable == vtable)
            return;
    if (gpuClassTypeCount == gpuClassTypeCapacity)
    {
        gpuClassTypeCapacity = gpuClassTypeCapacity ? gpuClassTypeCapacity * 2 : 16;
        gpuClassTypes = (GpuClassType *)realloc(gpuClassTypes, (size_t)gpuClassTypeCapacity * sizeof(GpuClassType));
        if (!gpuClassTypes)
        {
            fprintf(stderr, "tslang gpu: out of memory\n");
            exit(1);
        }
    }
    gpuClassTypes[gpuClassTypeCount].vtable = vtable;
    gpuClassTypes[gpuClassTypeCount].tag = tag;
    gpuClassTypeCount++;
}

typedef struct
{
    const void *vtable;
    size_t offset;
    const char *tag;
} GpuFieldType;

static GpuFieldType *gpuFieldTypes;
static int gpuFieldTypeCount;
static int gpuFieldTypeCapacity;

TSLANG_GPU_EXPORT void __tslang_gpu_field(const void *vtable, int64_t offset, const char *tag)
{
    if (!vtable || !tag || offset < 0)
        return;
    for (int i = 0; i < gpuFieldTypeCount; i++)
        if (gpuFieldTypes[i].vtable == vtable && gpuFieldTypes[i].offset == (size_t)offset)
            return;
    if (gpuFieldTypeCount == gpuFieldTypeCapacity)
    {
        gpuFieldTypeCapacity = gpuFieldTypeCapacity ? gpuFieldTypeCapacity * 2 : 16;
        gpuFieldTypes = (GpuFieldType *)realloc(gpuFieldTypes, (size_t)gpuFieldTypeCapacity * sizeof(GpuFieldType));
        if (!gpuFieldTypes)
        {
            fprintf(stderr, "tslang gpu: out of memory\n");
            exit(1);
        }
    }
    gpuFieldTypes[gpuFieldTypeCount].vtable = vtable;
    gpuFieldTypes[gpuFieldTypeCount].offset = (size_t)offset;
    gpuFieldTypes[gpuFieldTypeCount].tag = tag;
    gpuFieldTypeCount++;
}

// the type record of the array a class's field at `offset` holds
static const GpuTypeRecord *gpuFieldRecordOf(const void *vtable, size_t offset)
{
    for (int i = 0; i < gpuFieldTypeCount; i++)
        if (gpuFieldTypes[i].vtable == vtable && gpuFieldTypes[i].offset == offset)
            return (const GpuTypeRecord *)(gpuFieldTypes[i].tag - sizeof(GpuTypeRecord));
    fprintf(stderr, "tslang gpu: a kernel put another array into a field that holds one, of a class the launch was "
                    "not told of: under -mm=rc it cannot be counted\n");
    exit(1);
}

static const GpuTypeRecord *gpuClassRecordOf(const char *object)
{
    const void *vtable = *(const void *const *)object;
    for (int i = 0; i < gpuClassTypeCount; i++)
        if (gpuClassTypes[i].vtable == vtable)
            return (const GpuTypeRecord *)(gpuClassTypes[i].tag - sizeof(GpuTypeRecord));
    fprintf(stderr, "tslang gpu: a kernel put an object of a class the launch was not told of into a field: under "
                    "-mm=rc it cannot be counted\n");
    exit(1);
}

typedef struct
{
    char *before;
    char *after;
    const GpuTypeRecord *record; // an array's type; NULL: each object's class
} GpuRelink;

static GpuRelink *gpuRelinks;
static size_t gpuRelinkCount;
static size_t gpuRelinkCapacity;

// a field (or an element of an array of objects a field holds) the copy back finds changed; `record`: the type of
// the array a field holds, NULL for objects
static void gpuRelinkNote(char *before, char *after, const GpuTypeRecord *record)
{
    if (!gpuClassTypeCount || before == after)
        return;
    if (gpuRelinkCount == gpuRelinkCapacity)
    {
        gpuRelinkCapacity = gpuRelinkCapacity ? gpuRelinkCapacity * 2 : 64;
        gpuRelinks = (GpuRelink *)realloc(gpuRelinks, gpuRelinkCapacity * sizeof(GpuRelink));
        if (!gpuRelinks)
        {
            fprintf(stderr, "tslang gpu: out of memory\n");
            exit(1);
        }
    }
    gpuRelinks[gpuRelinkCount].before = before;
    gpuRelinks[gpuRelinkCount].after = after;
    gpuRelinks[gpuRelinkCount].record = record;
    gpuRelinkCount++;
}

// -mm=own (__tslang_gpu_own; docs/superpowers/specs/2026-12-14-gpu-own-design.md, R1 as revised): a field owns what it
// holds, and a kernel may only move objects between the fields of the launch's objects (`[a.next, b.next] = [b.next,
// a.next]`, `= null`, an exchange with a local). So each object a changed field holds now must be one a changed field
// held before, no more often: otherwise it has a second owner, which stops the program. One held before and not now
// has no owner left: it is freed, with its own class's routine, once every object is back.
static int gpuOwned;

TSLANG_GPU_EXPORT void __tslang_gpu_own(void)
{
    gpuOwned = 1;
}

typedef struct
{
    char *object;
    const GpuTypeRecord *record;
} GpuHeld;

static int gpuHeldCompare(const void *a, const void *b)
{
    const char *x = ((const GpuHeld *)a)->object;
    const char *y = ((const GpuHeld *)b)->object;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void gpuRelinksOwn(void)
{
    GpuHeld *before = (GpuHeld *)malloc((gpuRelinkCount + 1) * sizeof(GpuHeld));
    GpuHeld *after = (GpuHeld *)malloc((gpuRelinkCount + 1) * sizeof(GpuHeld));
    if (!before || !after)
    {
        fprintf(stderr, "tslang gpu: out of memory\n");
        exit(1);
    }
    size_t befores = 0, afters = 0;
    for (size_t i = 0; i < gpuRelinkCount; i++)
    {
        if (gpuRelinks[i].before)
        {
            before[befores].object = gpuRelinks[i].before;
            before[befores++].record = gpuRelinks[i].record;
        }
        if (gpuRelinks[i].after)
        {
            after[afters].object = gpuRelinks[i].after;
            after[afters++].record = gpuRelinks[i].record;
        }
    }
    qsort(before, befores, sizeof(GpuHeld), gpuHeldCompare);
    qsort(after, afters, sizeof(GpuHeld), gpuHeldCompare);

    // the counts of each object, side by side
    size_t b = 0, a = 0;
    while (b < befores || a < afters)
    {
        char *object = b < befores && (a >= afters || before[b].object <= after[a].object) ? before[b].object
                                                                                              : after[a].object;
        const GpuTypeRecord *record = NULL;
        size_t heldBefore = 0, heldAfter = 0;
        for (; b < befores && before[b].object == object; b++, heldBefore++)
            record = before[b].record;
        for (; a < afters && after[a].object == object; a++, heldAfter++)
            record = after[a].record;
        if (heldAfter > heldBefore)
        {
            fprintf(stderr, "tslang gpu: after a kernel ran, an object is held by more places than before (two threads "
                            "moved the same object, or a field took one another place still holds): under -mm=own each "
                            "object has one owner\n");
            exit(1);
        }
        if (heldAfter < heldBefore)
        {
            void *slot = object;
            (record ? record : gpuClassRecordOf(object))->release(&slot);
        }
    }

    free(before);
    free(after);
    gpuRelinkCount = 0;
}

static void gpuRelinksCount(void)
{
    if (gpuOwned)
    {
        gpuRelinksOwn();
        return;
    }

    for (size_t i = 0; i < gpuRelinkCount; i++)
        if (gpuRelinks[i].after)
        {
            void *slot = gpuRelinks[i].after;
            (gpuRelinks[i].record ? gpuRelinks[i].record : gpuClassRecordOf(gpuRelinks[i].after))->retain(&slot);
        }
    for (size_t i = 0; i < gpuRelinkCount; i++)
        if (gpuRelinks[i].before)
        {
            void *slot = gpuRelinks[i].before;
            (gpuRelinks[i].record ? gpuRelinks[i].record : gpuClassRecordOf(gpuRelinks[i].before))->release(&slot);
        }
    gpuRelinkCount = 0;
}

#define GPU_HOLDS_MAX 64
static GpuHold gpuHoldsNext[GPU_HOLDS_MAX];
static int gpuHoldsNextCount;

TSLANG_GPU_EXPORT void __tslang_gpu_counted(void)
{
    gpuCounted = 1;
}

TSLANG_GPU_EXPORT void __tslang_gpu_hold(const void *key, void *owner, const char *tag)
{
    if (gpuBatchDepth <= 0 || !key || !owner || !tag || gpuHoldsNextCount == GPU_HOLDS_MAX)
        return;
    gpuHoldsNext[gpuHoldsNextCount].key = key;
    gpuHoldsNext[gpuHoldsNextCount].owner = owner;
    gpuHoldsNext[gpuHoldsNextCount].tag = tag;
    gpuHoldsNextCount++;
}

// -mm=own: the batch keeps `key` on the GPU with no reference (its owner outlives the batch: an array made outside
// gpuBatch's function, docs/superpowers/specs/2026-12-14-gpu-own-design.md R2)
TSLANG_GPU_EXPORT void __tslang_gpu_keep(const void *key)
{
    if (gpuBatchDepth <= 0 || !key || gpuHoldsNextCount == GPU_HOLDS_MAX)
        return;
    gpuHoldsNext[gpuHoldsNextCount].key = key;
    gpuHoldsNext[gpuHoldsNextCount].owner = NULL;
    gpuHoldsNext[gpuHoldsNextCount].tag = NULL;
    gpuHoldsNextCount++;
}

static const GpuHold *gpuHoldOf(const GpuHold *holds, int count, const void *key)
{
    for (int i = 0; i < count; i++)
        if (holds[i].key == key)
            return &holds[i];
    return NULL;
}

// whether a batch keeps class objects on the GPU between its launches (not under -mm=rc)
static int gpuKeepingObjects(void)
{
    return gpuBatchDepth > 0 && !gpuCounted;
}
static GpuResident *gpuResident;
static int gpuResidentCount;
static int gpuResidentCapacity;
// the collector's allocator, from the program; and the free that goes with the table's memory
static GpuTableAlloc gpuTableAlloc;
static GpuTableFree gpuTableFree;
static GpuTableFree gpuResidentFree;

static void gpuResidentCheck(GpuResident *resident)
{
    // a typed array's elements do not move, nor does its length change
    if (!resident->host)
        return;
    if (resident->host->data != resident->hostData || resident->host->length != resident->length)
    {
        fprintf(stderr, "tslang gpu: an array the GPU holds in gpuBatch was resized by the CPU (length %lld, now "
                        "%lld): inside gpuBatch, leave the arrays given to gpuLaunch to the GPU\n",
                (long long)resident->length, (long long)resident->host->length);
        exit(1);
    }
}

// copies back what a kernel wrote, and frees the GPU's copy
static size_t gpuResidentRelease(GpuResident *resident)
{
    size_t bytes = 0;
    GpuDriver *driver = resident->driver;
    if (resident->data)
    {
        if (resident->written)
        {
            gpuResidentCheck(resident);
            bytes = (size_t)resident->length * resident->elementSize;
            GPU(driver, driver->toHost(resident->hostData, resident->data, bytes), "copying from the device");
        }
        gpuRelease(driver, resident->data);
    }
    gpuRelease(driver, resident->header);
    // -mm=rc: the batch's reference back, the array the CPU's again (it may be freed now)
    if (resident->release)
    {
        void (*release)(void **slot) = resident->release;
        resident->release = NULL;
        release(&resident->owner);
    }
    return bytes;
}

// whether a resident's elements and `count` bytes at `data` share any
static int gpuResidentOverlaps(const GpuResident *resident, const void *data, size_t count)
{
    const char *start = (const char *)resident->hostData;
    const char *end = start + (size_t)resident->length * resident->elementSize;
    return start < (const char *)data + count && (const char *)data < end;
}

// the GPU's copy of the array, made (and copied in) on its first launch in the batch. A typed array's view
// (`view`: its header is the launch's own, made for it) is the same one when its elements are: the same first
// element, length and element size. One whose elements overlap another's that the GPU holds (subarrays of one
// buffer that overlap) is not kept beside it, as the two copies would part: the GPU's finishes, that one goes
// back to the CPU, and this one is copied in from there. `overwritten`: the launch writes every element of it
// (GPU_ARRAY_WRITES_ALL), so one new to the GPU is not copied in.
static GpuResident *gpuResidentFor(GpuDriver *driver, TsArray *array, size_t elementSize, int view, int overwritten,
                                   size_t *bytesIn, const GpuHold *hold)
{
    size_t viewBytes = (size_t)array->length * elementSize;
    for (int i = 0; i < gpuResidentCount; i++)
    {
        GpuResident *resident = &gpuResident[i];
        int same;
        if (view)
        {
            if (resident->host || !gpuResidentOverlaps(resident, array->data, viewBytes ? viewBytes : 1))
                continue;
            same = resident->hostData == array->data && resident->length == array->length;
        }
        else
        {
            if (resident->host != array)
                continue;
            gpuResidentCheck(resident);
            same = 1;
        }
        if (same && resident->driver == driver && resident->elementSize == elementSize)
            return resident;
        // handed to another GPU (a kernel of another program's table), seen as other elements, or a view that
        // overlaps this one: start over
        gpuWait();
        gpuResidentRelease(resident);
        gpuResident[i] = gpuResident[--gpuResidentCount];
        // the slot left holds no array the collector should keep
        memset(&gpuResident[gpuResidentCount], 0, sizeof(GpuResident));
        // a view may overlap more than one: look again from the start (this slot now holds another)
        if (view)
        {
            i = -1;
            continue;
        }
        break;
    }

    if (gpuResidentCount == gpuResidentCapacity)
    {
        int capacity = gpuResidentCapacity ? gpuResidentCapacity * 2 : 16;
        size_t bytes = (size_t)capacity * sizeof(GpuResident);
        GpuResident *grown = (GpuResident *)(gpuTableAlloc ? gpuTableAlloc(bytes) : malloc(bytes));
        if (!grown)
        {
            fprintf(stderr, "tslang gpu: out of memory\n");
            exit(1);
        }
        memset(grown, 0, bytes);
        if (gpuResident)
        {
            memcpy(grown, gpuResident, (size_t)gpuResidentCount * sizeof(GpuResident));
            gpuResidentFree(gpuResident);
        }
        gpuResident = grown;
        gpuResidentCapacity = capacity;
        gpuResidentFree = gpuTableAlloc ? gpuTableFree : free;
    }

    GpuResident *resident = &gpuResident[gpuResidentCount++];
    memset(resident, 0, sizeof(*resident));
    resident->host = view ? NULL : array;
    resident->hostData = array->data;
    resident->length = array->length;
    resident->elementSize = elementSize;
    resident->driver = driver;
    if (hold && hold->tag)
    {
        const GpuTypeRecord *record = (const GpuTypeRecord *)(hold->tag - sizeof(GpuTypeRecord));
        if (record->retain && record->release)
        {
            resident->owner = hold->owner;
            record->retain(&resident->owner);
            resident->release = record->release;
        }
    }
    TsArray device = {0, 0, 0};
    if (array->length > 0)
    {
        size_t bytes = (size_t)array->length * elementSize;
        GPU(driver, gpuAlloc(driver, &resident->data, bytes), "allocating device memory");
        if (!overwritten)
        {
            GPU(driver, driver->toDevice(resident->data, array->data, bytes), "copying to the device");
            *bytesIn += bytes;
        }
        device.data = (void *)(uintptr_t)resident->data;
        device.length = device.capacity = array->length;
    }
    GPU(driver, gpuAlloc(driver, &resident->header, sizeof(TsArray)), "allocating device memory");
    GPU(driver, driver->toDevice(resident->header, &device, sizeof(TsArray)), "copying to the device");
    return resident;
}

// -mm=own: the program frees `block` (its module's __tslang_free_block, which tslang/gpu.cpp makes call this in a
// module whose launches keep arrays, __tslang_gpu_keep). An array a batch keeps - its header or its elements - is
// forgotten first: the GPU is done with it, its copy freed and not copied back, so the batch's end writes no freed
// memory and a new array given the same address is not taken for it (docs/superpowers/specs/2026-12-14-gpu-own-design.md,
// R2 as revised). One flag test when no batch runs.
TSLANG_GPU_EXPORT void __tslang_gpu_freeing(const void *block)
{
    if (gpuBatchDepth <= 0 || !block)
        return;
    for (int i = 0; i < gpuResidentCount; i++)
    {
        GpuResident *resident = &gpuResident[i];
        if ((const void *)resident->host != block && resident->hostData != block)
            continue;
        gpuWait();
        if (resident->driver->makeCurrent)
            GPU(resident->driver, resident->driver->makeCurrent(), "making the GPU current");
        resident->written = 0;
        gpuResidentRelease(resident);
        gpuResident[i] = gpuResident[--gpuResidentCount];
        memset(&gpuResident[gpuResidentCount], 0, sizeof(GpuResident));
        i = -1;
    }
}

// -mm=rc: an array a batch holds, back to the CPU before a launch copies it by itself (one of class objects): the
// GPU's writes come back first, so that the launch has them
static void gpuResidentEvict(const TsArray *array, int view)
{
    for (int i = 0; i < gpuResidentCount; i++)
    {
        GpuResident *resident = &gpuResident[i];
        size_t bytes = (size_t)(array->length > 0 ? array->length : 1) * resident->elementSize;
        if (view ? resident->host || !gpuResidentOverlaps(resident, array->data, bytes) : resident->host != array)
            continue;
        gpuWait();
        if (resident->driver->makeCurrent)
            GPU(resident->driver, resident->driver->makeCurrent(), "making the GPU current");
        gpuResidentRelease(resident);
        gpuResident[i] = gpuResident[--gpuResidentCount];
        memset(&gpuResident[gpuResidentCount], 0, sizeof(GpuResident));
        i = -1;
    }
}

static double gpuNow(void);
static int gpuProfile(void);

// alloc and release: the collector's GC_malloc_uncollectable and GC_free (see above)
TSLANG_GPU_EXPORT void __tslang_gpu_batch_begin(GpuTableAlloc alloc, GpuTableFree release)
{
    if (alloc && release)
    {
        gpuTableAlloc = alloc;
        gpuTableFree = release;
    }
    gpuBatchDepth++;
}

// gpuBarrier(), gpuShared() and the rest outside a GPU's block: a kernel that uses them was called on the CPU
// (tslang/gpu.cpp puts a call of this where they are in the program's CPU code)
TSLANG_GPU_EXPORT void __tslang_gpu_cpu_only(const char *what)
{
    fprintf(stderr, "tslang gpu: %s is for a kernel gpuLaunch runs on the GPU, and was called on the CPU\n", what);
    exit(1);
}

// a kernel called on the CPU wrote past an array's end, which a kernel does not grow (on the GPU the write is not
// made, and reported: gpuFaultReport); the array may be a typed array's view, elements of another's store
// (MLIRGenImpl's mlirGenGrowArrayForWrite)
TSLANG_GPU_EXPORT void __tslang_gpu_past_end(void)
{
    fflush(stdout);
    fprintf(stderr, "tslang gpu: a kernel called on the CPU wrote past the end of an array, which a kernel does not "
                    "grow\n");
    exit(1);
}

static size_t gpuKeptObjectsRelease(int *objectCount);

static void gpuBatchEnd(const char *what);

TSLANG_GPU_EXPORT void __tslang_gpu_batch_end(void)
{
    gpuBatchEnd("gpuBatch end");
}

// Launches in a row (tslang/gpu.cpp's keepLaunchRowsOnGpu): gpuLaunch calls with nothing between them that reads
// or writes the program's memory are a batch, without the asking: their arrays stay on the GPU from the first to
// the last. Unlike gpuBatch's, each launch waits for its kernel, so a fault is reported by the kernel's name and
// stops the program before the next launch, as it does without the row.
// TSLANG_GPU_ROWS=0: each launch copies its arrays, as before.
static int gpuLaunchesDepth;

static int gpuRowsOn(void)
{
    static int on = -1;
    if (on < 0)
    {
        const char *value = getenv("TSLANG_GPU_ROWS");
        on = !(value && value[0] == '0');
    }
    return on;
}

TSLANG_GPU_EXPORT void __tslang_gpu_launches_begin(GpuTableAlloc alloc, GpuTableFree release)
{
    if (!gpuRowsOn())
        return;
    gpuLaunchesDepth++;
    __tslang_gpu_batch_begin(alloc, release);
}

TSLANG_GPU_EXPORT void __tslang_gpu_launches_end(void)
{
    if (!gpuRowsOn() || gpuLaunchesDepth <= 0)
        return;
    gpuLaunchesDepth--;
    gpuBatchEnd("launches in a row end");
}

static void gpuBatchEnd(const char *what)
{
    if (gpuBatchDepth <= 0 || --gpuBatchDepth > 0)
        return;

    // the launches of the batch finish before their arrays come back
    gpuWait();

    double start = gpuProfile() ? gpuNow() : 0;
    size_t bytesOut = 0;
    int count = gpuResidentCount;
    for (int i = 0; i < gpuResidentCount; i++)
    {
        GpuDriver *driver = gpuResident[i].driver;
        if (driver->makeCurrent)
            GPU(driver, driver->makeCurrent(), "making the GPU current");
        bytesOut += gpuResidentRelease(&gpuResident[i]);
    }
    // the arrays are the collector's again
    if (gpuResident)
        memset(gpuResident, 0, (size_t)gpuResidentCount * sizeof(GpuResident));
    gpuResidentCount = 0;

    // the class objects the batch kept: their fields back into them
    int objectCount = 0;
    bytesOut += gpuKeptObjectsRelease(&objectCount);

    if (gpuProfile() && (count > 0 || objectCount > 0))
    {
        double took = gpuNow() - start;
        // (the row keeps the name: a constant)
        gpuProfileAdd(strcmp(what, "gpuBatch end") == 0 ? "(gpuBatch end)" : "(launches in a row end)", 0, 0, 0, 0,
                      took, (double)bytesOut);
        if (gpuProfileLines())
            fprintf(stderr, "tslang gpu: %s: %d arrays, %d objects, out %.3f ms (%.1f MB)\n", what, count,
                    objectCount, took, bytesOut / 1e6);
    }
}

// An array the GPU holds in a batch (gpuBatch, launches in a row) is the CPU's again: the launches finish, what they
// wrote comes back and the GPU's copy goes, so the CPU may read it and change its length; the next launch copies it
// in again. gpuFilter's own code calls it on the arrays it reads and sizes on the CPU (MLIRGenImpl's
// mlirGenGpuCallbackBuiltin), and gpuArray, gpuRead and gpuWrite on the CPU's array they copy from or to. An array the GPU does not hold is left as it is.
// gpuSort's order applied to its array in place under -mm=own (MLIRGenImpl's .gpuPermute): the element at i is the
// one that was at order[i]. Elements of `elementSize` bytes (0: an object's pointer)
TSLANG_GPU_EXPORT void __tslang_gpu_array_permute(TsArray *array, TsArray *order, int32_t elementSize)
{
    size_t size = elementSize > 0 ? (size_t)elementSize : sizeof(void *);
    if (!array || !order || array->length <= 1 || order->length != array->length)
        return;
    size_t bytes = (size_t)array->length * size;
    char *copy = (char *)malloc(bytes);
    if (!copy)
    {
        fprintf(stderr, "tslang gpu: out of memory\n");
        exit(1);
    }
    memcpy(copy, array->data, bytes);
    const int32_t *at = (const int32_t *)order->data;
    for (int64_t i = 0; i < array->length; i++)
        memcpy((char *)array->data + (size_t)i * size, copy + (size_t)at[i] * size, size);
    free(copy);
}

TSLANG_GPU_EXPORT void __tslang_gpu_array_back(TsArray *array)
{
    for (int i = 0; i < gpuResidentCount; i++)
    {
        if (gpuResident[i].host != array)
            continue;
        gpuWait();
        GpuDriver *driver = gpuResident[i].driver;
        if (driver->makeCurrent)
            GPU(driver, driver->makeCurrent(), "making the GPU current");
        gpuResidentRelease(&gpuResident[i]);
        gpuResident[i] = gpuResident[--gpuResidentCount];
        // the slot left holds no array the collector should keep
        memset(&gpuResident[gpuResidentCount], 0, sizeof(GpuResident));
        return;
    }
}

// ---- GpuArray: arrays that live on the GPU for as long as the program keeps them
//
// gpuArray(a) / gpuArray<T>(n) make one (tslang/gpu.cpp passes the table of the program's kernels, which says which
// GPU), gpuLaunch takes it where the kernel has an array and passes the GPU's header with no copy, gpuRead and
// gpuWrite copy between it and an array of the CPU's, gpuFree gives its memory back.
//
// What the program holds is a handle in the collector's memory (GC_malloc_atomic: the collector does not look
// inside it), pointing at the runtime's record (malloc's). The record's `link` is the handle, registered with the
// collector as a disappearing link: the collector clears it when it finds the program no longer holds the handle.
// gpuArraySweep, at the next gpuArray, gives the GPU memory of those records back, and an allocation the GPU has
// no room for runs the collector first and tries again: so a GpuArray the program forgot to gpuFree does not keep
// its GPU memory until the program ends. gpuFree gives the GPU memory back at once and keeps the record, marked
// freed, until the handle goes, so that a use after it is told apart from a bad pointer and stops the program
// with a message. The collector's functions come from the program (tslang/gpu.cpp): this runtime is not linked
// with the collector.
typedef struct
{
    void *(*alloc)(size_t);                          // GC_malloc_atomic
    int (*link)(void **link, const void *object);    // GC_general_register_disappearing_link
    void (*collect)(void);                           // GC_gcollect
} GpuCollector;

typedef struct GpuArray
{
    void *link;               // the program's handle; the collector clears it when the handle is gone
    struct GpuArray *next;    // every record, for gpuArraySweep
    int freed;
    GpuDriver *driver;
    GpuPtr data;
    GpuPtr header;
    int64_t length;
    size_t elementSize;
} GpuArray;

typedef struct
{
    uint32_t magic;
    GpuArray *array;
} GpuArrayHandle;

#define GPU_ARRAY_MAGIC 0x47505541u // "GPUA"

static GpuArray *gpuArrays;
// bytes of GPU memory the GpuArrays not freed hold, and how many of them were made since the collector last ran
static size_t gpuArrayBytes;
static size_t gpuArrayBytesSinceCollect;
static size_t gpuArrayBytesAfterCollect;
#define GPU_ARRAY_COLLECT_MIN ((size_t)256 << 20)

static GpuArray *gpuArrayCheck(void *given, const char *what)
{
    GpuArrayHandle *handle = (GpuArrayHandle *)given;
    if (!handle || handle->magic != GPU_ARRAY_MAGIC)
    {
        fprintf(stderr, "tslang gpu: %s was given a GpuArray that gpuArray() did not make (%s)\n", what,
                handle ? "not one" : "null");
        exit(1);
    }
    GpuArray *array = handle->array;
    if (array->freed)
    {
        fprintf(stderr, "tslang gpu: %s was given a GpuArray after gpuFree()\n", what);
        exit(1);
    }
    if (array->driver->makeCurrent)
        GPU(array->driver, array->driver->makeCurrent(), "making the GPU current");
    return array;
}

static void gpuArrayRelease(GpuArray *array)
{
    GpuDriver *driver = array->driver;
    if (driver->makeCurrent)
        GPU(driver, driver->makeCurrent(), "making the GPU current");
    if (array->data)
        driver->free(array->data);
    if (array->header)
        driver->free(array->header);
    array->data = array->header = 0;
    gpuArrayBytes -= (size_t)array->length * array->elementSize;
}

// the GPU memory of the GpuArrays the program no longer holds, given back; the number of bytes
static size_t gpuArraySweep(void)
{
    size_t bytes = 0;
    int waited = 0;
    for (GpuArray **at = &gpuArrays; *at;)
    {
        GpuArray *array = *at;
        if (*(void *volatile *)&array->link)
        {
            at = &array->next;
            continue;
        }
        if (!array->freed)
        {
            // a launch still running may have been given it
            if (!waited)
            {
                gpuWait();
                waited = 1;
            }
            bytes += (size_t)array->length * array->elementSize;
            gpuArrayRelease(array);
        }
        *at = array->next;
        free(array);
    }
    if (bytes && gpuProfileLines())
        fprintf(stderr, "tslang gpu: GpuArrays the program no longer holds: %.1f MB given back\n", bytes / 1e6);
    return bytes;
}

// the collector run, and the GPU memory of the GpuArrays it finds gone given back; the number of bytes
static size_t gpuArrayCollect(const GpuCollector *collector)
{
    if (!collector->collect)
        return gpuArraySweep();
    collector->collect();
    size_t bytes = gpuArraySweep();
    gpuArrayBytesSinceCollect = 0;
    gpuArrayBytesAfterCollect = gpuArrayBytes;
    return bytes;
}

// device memory for a GpuArray; when the GPU has no room, the collector runs and the GpuArrays it finds gone give
// theirs back first
static void gpuArrayAlloc(GpuDriver *driver, const GpuCollector *collector, GpuPtr *memory, size_t bytes)
{
    GpuResult r = driver->alloc(memory, bytes);
    // the memory the launches left for the next ones first
    if (r != 0 && gpuCacheEmpty(driver))
        r = driver->alloc(memory, bytes);
    if (r != 0 && collector)
    {
        if (gpuArrayCollect(collector) > 0)
        {
            if (driver->makeCurrent)
                GPU(driver, driver->makeCurrent(), "making the GPU current");
            r = driver->alloc(memory, bytes);
        }
    }
    if (r != 0)
        gpuFail(driver, "allocating device memory", r);
}

TSLANG_GPU_EXPORT void *__tslang_gpu_array_new(const TsGpuImage *images, int32_t imageCount, const TsArray *from,
                                               int64_t length, int32_t elementSize, const GpuCollector *collector)
{
    // The collector runs on the CPU's allocations, and a GpuArray is a few bytes of them: so it is run here too,
    // when the GpuArrays made since it last ran hold as much GPU memory as the ones before (or 256 MB). A GPU
    // that runs out of memory would not always say so: Windows moves device memory out to the CPU's instead.
    size_t wanted = (size_t)(from ? from->length : length) * (size_t)elementSize;
    if (from)
        __tslang_gpu_array_back((TsArray *)from);
    if (collector && gpuArrayBytesSinceCollect + wanted >=
                         (gpuArrayBytesAfterCollect > GPU_ARRAY_COLLECT_MIN ? gpuArrayBytesAfterCollect
                                                                            : GPU_ARRAY_COLLECT_MIN))
        gpuArrayCollect(collector);
    else
        gpuArraySweep();

    void *module = NULL;
    GpuDriver *driver = gpuChoose(images, imageCount, &module);
    if (driver->makeCurrent)
        GPU(driver, driver->makeCurrent(), "making the GPU current");

    if (from)
        length = from->length;
    if (length < 0)
    {
        fprintf(stderr, "tslang gpu: gpuArray(n) of %lld elements\n", (long long)length);
        exit(1);
    }

    GpuArray *array = (GpuArray *)calloc(1, sizeof(GpuArray));
    GpuArrayHandle *handle =
        (GpuArrayHandle *)(collector ? collector->alloc(sizeof(GpuArrayHandle)) : calloc(1, sizeof(GpuArrayHandle)));
    if (!array || !handle)
    {
        fprintf(stderr, "tslang gpu: out of memory\n");
        exit(1);
    }
    handle->magic = GPU_ARRAY_MAGIC;
    handle->array = array;
    array->link = handle;
    array->driver = driver;
    array->length = length;
    array->elementSize = (size_t)elementSize;

    double start = gpuProfile() ? gpuNow() : 0;
    TsArray device = {0, 0, 0};
    size_t bytes = (size_t)length * (size_t)elementSize;
    if (length > 0)
    {
        gpuArrayAlloc(driver, collector, &array->data, bytes);
        gpuArrayBytes += bytes;
        gpuArrayBytesSinceCollect += bytes;
        const void *source = from ? from->data : NULL;
        void *zeros = NULL;
        if (!source)
        {
            zeros = calloc(1, bytes);
            if (!zeros)
            {
                fprintf(stderr, "tslang gpu: out of memory\n");
                exit(1);
            }
            source = zeros;
        }
        GPU(driver, driver->toDevice(array->data, source, bytes), "copying to the device");
        free(zeros);
        device.data = (void *)(uintptr_t)array->data;
        device.length = device.capacity = length;
    }
    gpuArrayAlloc(driver, collector, &array->header, sizeof(TsArray));
    GPU(driver, driver->toDevice(array->header, &device, sizeof(TsArray)), "copying to the device");
    if (gpuProfile())
    {
        double took = gpuNow() - start;
        gpuProfileAdd("(gpuArray)", 0, took, from ? (double)bytes : 0, 0, 0, 0);
        if (gpuProfileLines())
            fprintf(stderr, "tslang gpu: gpuArray of %lld: in %.3f ms (%.1f MB)\n", (long long)length, took,
                    (from ? bytes : 0) / 1e6);
    }

    // kept until the program no longer holds the handle (with no collector, until the program ends; under -mm=rc
    // until its last reference goes, __tslang_gpu_array_release)
    if (collector && collector->link)
        collector->link(&array->link, handle);
    array->next = gpuArrays;
    gpuArrays = array;
    return handle;
}

TSLANG_GPU_EXPORT int64_t __tslang_gpu_array_length(void *handle)
{
    return gpuArrayCheck(handle, "GpuArray.length")->length;
}

static void gpuArrayCopy(void *handle, TsArray *host, int32_t elementSize, int toHost)
{
    const char *what = toHost ? "gpuRead" : "gpuWrite";
    // the launches before it finish first: their results are what gpuRead reads, and what gpuWrite replaces
    gpuWait();
    GpuArray *array = gpuArrayCheck(handle, what);
    if (!host)
    {
        fprintf(stderr, "tslang gpu: %s was given no array\n", what);
        exit(1);
    }
    if (host->length != array->length || (size_t)elementSize != array->elementSize)
    {
        fprintf(stderr, "tslang gpu: %s copies between a GpuArray of %lld and an array of the same length, not of %lld\n",
                what, (long long)array->length, (long long)host->length);
        exit(1);
    }
    if (array->length == 0)
        return;

    // one a batch holds: gpuWrite copies what its launches wrote, and the batch's end does not undo gpuRead
    __tslang_gpu_array_back(host);
    double start = gpuProfile() ? gpuNow() : 0;
    size_t bytes = (size_t)array->length * array->elementSize;
    GpuDriver *driver = array->driver;
    if (toHost)
        GPU(driver, driver->toHost(host->data, array->data, bytes), "copying from the device");
    else
        GPU(driver, driver->toDevice(array->data, host->data, bytes), "copying to the device");
    if (gpuProfile())
    {
        double took = gpuNow() - start;
        if (toHost)
            gpuProfileAdd("(gpuRead)", 0, 0, 0, 0, took, (double)bytes);
        else
            gpuProfileAdd("(gpuWrite)", 0, took, (double)bytes, 0, 0, 0);
        if (gpuProfileLines())
            fprintf(stderr, "tslang gpu: %s of %lld: %.3f ms (%.1f MB)\n", what, (long long)array->length, took,
                    bytes / 1e6);
    }
}

TSLANG_GPU_EXPORT void __tslang_gpu_array_read(void *handle, TsArray *host, int32_t elementSize)
{
    gpuArrayCopy(handle, host, elementSize, 1);
}

TSLANG_GPU_EXPORT void __tslang_gpu_array_write(void *handle, TsArray *host, int32_t elementSize)
{
    gpuArrayCopy(handle, host, elementSize, 0);
}

#define GPU_ARRAY_REST INT64_MAX // gpuWrite's count, not given: to the end of the array it copies from

// count elements of host, from its element from on, into the GpuArray from its element at on
TSLANG_GPU_EXPORT void __tslang_gpu_array_write_part(void *handle, TsArray *host, int32_t elementSize, int64_t at,
                                                     int64_t from, int64_t count)
{
    // (as for the whole: the launches before it finish first)
    gpuWait();
    GpuArray *array = gpuArrayCheck(handle, "gpuWrite");
    if (!host || (size_t)elementSize != array->elementSize)
    {
        fprintf(stderr, "tslang gpu: gpuWrite was given %s\n", host ? "an array of other elements" : "no array");
        exit(1);
    }
    int64_t length = (int64_t)host->length, room = array->length;
    if (count == GPU_ARRAY_REST && from >= 0 && from <= length)
        count = length - from;
    // (no sums: they could overflow)
    if (from < 0 || from > length || count < 0 || count > length - from)
    {
        fprintf(stderr, "tslang gpu: gpuWrite of %lld elements from element %lld on of an array of %lld\n",
                count == GPU_ARRAY_REST ? 0LL : (long long)count, (long long)from, (long long)length);
        exit(1);
    }
    if (at < 0 || at > room || count > room - at)
    {
        fprintf(stderr, "tslang gpu: gpuWrite of %lld elements to element %lld on of a GpuArray of %lld\n",
                (long long)count, (long long)at, (long long)room);
        exit(1);
    }
    if (count == 0)
        return;

    __tslang_gpu_array_back(host);
    double start = gpuProfile() ? gpuNow() : 0;
    size_t size = array->elementSize, bytes = (size_t)count * size;
    GpuDriver *driver = array->driver;
    GPU(driver, driver->toDevice(array->data + (size_t)at * size, (const char *)host->data + (size_t)from * size, bytes),
        "copying to the device");
    if (gpuProfile())
    {
        double took = gpuNow() - start;
        gpuProfileAdd("(gpuWrite)", 0, took, (double)bytes, 0, 0, 0);
        if (gpuProfileLines())
            fprintf(stderr, "tslang gpu: gpuWrite of %lld of %lld: %.3f ms (%.1f MB)\n", (long long)count,
                    (long long)room, took, bytes / 1e6);
    }
}

TSLANG_GPU_EXPORT void __tslang_gpu_array_free(void *handle)
{
    gpuWait();
    GpuArray *array = gpuArrayCheck(handle, "gpuFree");
    // given back already: it is no reason for the collector to run (a loop that makes and frees one each time)
    size_t bytes = (size_t)array->length * array->elementSize;
    gpuArrayBytesSinceCollect -= bytes < gpuArrayBytesSinceCollect ? bytes : gpuArrayBytesSinceCollect;
    gpuArrayRelease(array);
    array->freed = 1;
}

// -mm=rc: a GpuArray's handle is a counted block (the collector table's alloc under rc, tslang/gpu.cpp): its
// count (CountedBlock.h) one when made, the caller's (the stubs that make one say their result is owned,
// MLIRGenImpl::gpuArrayStub), and the handle's release routine (OwnershipRoutineLogic, GpuArrayType) calls __tslang_gpu_array_release on
// its last reference: the GPU memory given back (after any launch still running that may use it), and the handle.
TSLANG_GPU_EXPORT void *__tslang_gpu_array_counted_alloc(size_t bytes)
{
    return countedBlockNew(bytes);
}

TSLANG_GPU_EXPORT void __tslang_gpu_array_release(void *given)
{
    GpuArrayHandle *handle = (GpuArrayHandle *)given;
    if (!handle || handle->magic != GPU_ARRAY_MAGIC)
        return;
    GpuArray *array = handle->array;
    if (!array->freed)
    {
        gpuWait();
        size_t bytes = (size_t)array->length * array->elementSize;
        gpuArrayBytesSinceCollect -= bytes < gpuArrayBytesSinceCollect ? bytes : gpuArrayBytesSinceCollect;
        gpuArrayRelease(array);
        array->freed = 1;
    }
    // the record goes at the next sweep (gpuArraySweep: no handle)
    array->link = NULL;
    handle->magic = 0;
    countedBlockFree(handle);
}

// The class objects of a launch (GPU_OBJECT and GPU_OBJECTS arguments): each object once, by its address, however
// often the arguments name it (an array may list one twice, and another argument the same one), so the kernel sees
// one object, as the CPU does. All of them go to the GPU in one block and come back from it after the kernel ran,
// each into its own object.
typedef struct
{
    char *host;    // the object
    size_t bytes;  // of its fields the launch uses (a subclass's object listed as its base's has more)
    size_t offset; // in the block
    const GpuVtable *cls; // its class, whose pointer fields are followed (NULL: none)
    size_t elementSize;   // an array a field holds (`host` its header): its element's size; 0 for an object
} GpuObject;

// An array a field of an object holds (`verts: number[]`) goes to the GPU with the objects, in their block: its
// header (the GPU's, pointing at the elements after it) and its elements, GPU_FIELD_ARRAY_HEADER bytes in. The
// field points at that header there, and after the kernel the elements come back into the array (the kernel does
// not change its length). An array that is also an argument of the launch is that one copy too.
//
// An array of class objects a field holds (`bodies: Body[]`, its element size GPU_FIELD_OBJECTS) is the GPU's
// pointers to the objects' copies, which the launch has too (they are followed as a field's object is); a kernel may
// store into it (`s.bodies[0] = s.bodies[1]`), and coming back each pointer is the CPU's object again (one that is
// no copy's leaves the element as it was).
#define GPU_FIELD_ARRAY_HEADER 32
#define GPU_FIELD_OBJECTS 0xffff

typedef GpuPtr (*GpuDeviceOf)(char *host, void *context);
typedef char *(*GpuHostOf)(GpuPtr device, void *context);

static size_t gpuFieldElementBytes(size_t elementSize)
{
    return elementSize == GPU_FIELD_OBJECTS ? sizeof(GpuPtr) : elementSize;
}

static void gpuFieldArrayIn(char *copy, GpuPtr device, TsArray *host, size_t elementSize, GpuDeviceOf deviceOf,
                            void *context)
{
    TsArray header = {(void *)(uintptr_t)(device + GPU_FIELD_ARRAY_HEADER), host->length, host->length};
    memcpy(copy, &header, sizeof(header));
    if (host->length <= 0)
        return;
    if (elementSize != GPU_FIELD_OBJECTS)
    {
        memcpy(copy + GPU_FIELD_ARRAY_HEADER, host->data, (size_t)host->length * elementSize);
        return;
    }
    for (int64_t i = 0; i < host->length; i++)
    {
        char *object = ((char **)host->data)[i];
        GpuPtr pointer = object ? deviceOf(object, context) : 0;
        memcpy(copy + GPU_FIELD_ARRAY_HEADER + (size_t)i * sizeof(GpuPtr), &pointer, sizeof(pointer));
    }
}

static void gpuFieldArrayOut(const char *copy, TsArray *host, size_t bytes, size_t elementSize, GpuHostOf hostOf,
                             void *context)
{
    int64_t length = (int64_t)((bytes - GPU_FIELD_ARRAY_HEADER) / gpuFieldElementBytes(elementSize));
    if (host->length != length)
    {
        fprintf(stderr, "tslang gpu: an array a field of an object holds was resized by the CPU while the GPU had it "
                        "(length %lld, now %lld): inside gpuBatch, leave the objects given to gpuLaunch to the GPU\n",
                (long long)length, (long long)host->length);
        exit(1);
    }
    if (length <= 0)
        return;
    if (elementSize != GPU_FIELD_OBJECTS)
    {
        memcpy(host->data, copy + GPU_FIELD_ARRAY_HEADER, (size_t)length * elementSize);
        return;
    }
    for (int64_t i = 0; i < length; i++)
    {
        GpuPtr pointer;
        memcpy(&pointer, copy + GPU_FIELD_ARRAY_HEADER + (size_t)i * sizeof(GpuPtr), sizeof(pointer));
        char *object = pointer ? hostOf(pointer, context) : NULL;
        if (!pointer || object)
        {
            gpuRelinkNote(((char **)host->data)[i], object, NULL);
            ((char **)host->data)[i] = object;
        }
    }
}

typedef struct
{
    GpuObject *objects; // sorted by host
    size_t count;
    char *staging; // the block on the CPU
    size_t bytes;
    GpuPtr block;
    int kept; // in a batch: the objects are the batch's (gpuKept), copied back at its end
} GpuObjects;

static int gpuObjectCompare(const void *a, const void *b)
{
    const GpuObject *x = (const GpuObject *)a;
    const GpuObject *y = (const GpuObject *)b;
    return x->host < y->host ? -1 : x->host > y->host ? 1 : 0;
}

static int gpuHasObjects(int32_t argc, const int32_t *kinds)
{
    for (int k = 0; k < argc; k++)
        if (kinds[k] > 0 && (kinds[k] & (GPU_OBJECT | GPU_OBJECTS)))
            return 1;
    return 0;
}

// Fields that hold other objects: on the GPU they point at the GPU's copies. Going in, each such field of an
// object's copy becomes its object's copy's address (`deviceOf`; a field the launch did not take as an object, NULL
// or no class's, is left); coming back, the GPU's address becomes the CPU's object again (`hostOf`), so that a kernel
// may change which object a field holds (`a.next = b`, `a.next = null`). An address that is no copy's (one the kernel
// did not change) gives back what the field held.
static void gpuLinksToDevice(char *copy, const GpuVtable *cls, GpuDeviceOf deviceOf, void *context)
{
    for (int64_t i = 0; cls && i < cls->pointerCount; i++)
    {
        char **field = (char **)(copy + GPU_FIELD_OFFSET(cls->pointers[i]));
        GpuPtr device = *field ? deviceOf(*field, context) : 0;
        if (device)
            memcpy(field, &device, sizeof(device));
    }
}

static void gpuLinksToHost(char *copy, const char *host, const GpuVtable *cls, GpuHostOf hostOf, void *context)
{
    for (int64_t i = 0; cls && i < cls->pointerCount; i++)
    {
        size_t offset = GPU_FIELD_OFFSET(cls->pointers[i]);
        GpuPtr device;
        memcpy(&device, copy + offset, sizeof(device));
        char *object = device ? hostOf(device, context) : NULL;
        if (device && !object)
            memcpy(&object, host + offset, sizeof(object));
        if (gpuClassTypeCount)
        {
            char *before;
            memcpy(&before, host + offset, sizeof(before));
            if (before != object)
                gpuRelinkNote(before, object,
                              GPU_FIELD_ARRAY(cls->pointers[i]) ? gpuFieldRecordOf(cls->vtable, offset) : NULL);
        }
        memcpy(copy + offset, &object, sizeof(object));
    }
}

// ---- gpuBatch: class objects that stay on the GPU between launches
//
// Inside gpuBatch an object a launch hands the GPU is copied in on its first launch and stays: the next launch
// that names it (in an array of them, or alone) has the same copy, and the outermost end of the batch copies the
// fields back into each object. As with arrays, the CPU is not to change their fields inside the batch: the GPU's
// copy is what comes back. An array of objects is kept too, as the GPU's pointers to the copies; the CPU may change
// it (a launch sees that its pointers are not those it was kept with, and makes it again), as the GPU only reads it.
// The tables are the collector's memory (gpuTableAlloc), so that the objects stay alive until the batch ends.

typedef struct
{
    char *host;    // the object
    size_t bytes;  // copied
    GpuPtr device; // its copy
    int block;     // in gpuKeptBlocks
    const GpuVtable *cls;
    size_t elementSize; // an array a field holds (GpuObject's)
} GpuKeptObject;

typedef struct
{
    GpuDriver *driver;
    GpuPtr block;
    size_t bytes;
} GpuKeptBlock;

typedef struct
{
    TsArray *host;
    char **pointers; // the array's pointers when it was kept (malloc's), to see that it is still as it was
    int64_t length;
    GpuDriver *driver;
    GpuPtr data;
    GpuPtr header;
} GpuKeptArray;

static GpuKeptObject *gpuKept; // sorted by host
static size_t gpuKeptCount;
static size_t gpuKeptCapacity;
static GpuTableFree gpuKeptFree;
static GpuKeptBlock *gpuKeptBlocks;
static int gpuKeptBlockCount;
static GpuKeptArray *gpuKeptArrays;
static int gpuKeptArrayCount;
static int gpuKeptArrayCapacity;
static GpuTableFree gpuKeptArraysFree;

// a table the collector sees (its allocator's, from the program), grown to `capacity` entries
static void *gpuTableGrow(void *table, size_t usedBytes, size_t bytes, GpuTableFree *release)
{
    void *grown = gpuTableAlloc ? gpuTableAlloc(bytes) : malloc(bytes);
    if (!grown)
    {
        fprintf(stderr, "tslang gpu: out of memory\n");
        exit(1);
    }
    memset(grown, 0, bytes);
    if (table)
    {
        memcpy(grown, table, usedBytes);
        (*release)(table);
    }
    *release = gpuTableAlloc ? gpuTableFree : free;
    return grown;
}

static int gpuKeptCompare(const void *a, const void *b)
{
    const GpuKeptObject *x = (const GpuKeptObject *)a;
    const GpuKeptObject *y = (const GpuKeptObject *)b;
    return x->host < y->host ? -1 : x->host > y->host ? 1 : 0;
}

static GpuKeptObject *gpuKeptFind(const char *host)
{
    size_t low = 0, high = gpuKeptCount;
    while (low < high)
    {
        size_t middle = (low + high) / 2;
        if (gpuKept[middle].host < host)
            low = middle + 1;
        else
            high = middle;
    }
    return low < gpuKeptCount && gpuKept[low].host == host ? &gpuKept[low] : NULL;
}

// a kept object's copy, or one of the objects (sorted) being kept with it
typedef struct
{
    const GpuObject *objects;
    size_t count;
    GpuPtr block;
} GpuKeepContext;

static GpuPtr gpuKeptDeviceOf(char *host, void *context)
{
    const GpuKeepContext *keep = (const GpuKeepContext *)context;
    size_t low = 0, high = keep->count;
    while (low < high)
    {
        size_t middle = (low + high) / 2;
        if (keep->objects[middle].host < host)
            low = middle + 1;
        else
            high = middle;
    }
    if (low < keep->count && keep->objects[low].host == host && keep->objects[low].offset != (size_t)-1)
        return keep->block + keep->objects[low].offset;
    GpuKeptObject *kept = gpuKeptFind(host);
    if (kept)
        return kept->device;
    // an array a field holds that the batch keeps as an argument (gpuResident): that copy, which may be written
    for (int i = 0; i < gpuResidentCount; i++)
        if (gpuResident[i].host == (TsArray *)host)
        {
            gpuResident[i].written = 1;
            return gpuResident[i].header;
        }
    return 0;
}

// the objects (sorted, each once) the batch keeps: those it has not yet go to the GPU in one block
static void gpuKeepObjects(GpuDriver *driver, GpuObject *objects, size_t count, size_t *bytesIn)
{
    size_t total = 0;
    size_t fresh = 0;
    for (size_t i = 0; i < count; i++)
    {
        GpuKeptObject *kept = gpuKeptFind(objects[i].host);
        if (kept)
        {
            if (gpuKeptBlocks[kept->block].driver != driver || kept->bytes < objects[i].bytes)
            {
                fprintf(stderr, "tslang gpu: an object the GPU holds in gpuBatch was given to a kernel %s: give "
                                "each object to the kernels of one GPU, as its own class\n",
                        gpuKeptBlocks[kept->block].driver != driver ? "of another GPU" : "as a bigger class");
                exit(1);
            }
            objects[i].offset = (size_t)-1;
            continue;
        }
        fresh++;
        objects[i].offset = total;
        total += (objects[i].bytes + 15) & ~(size_t)15;
    }
    if (!fresh)
        return;

    if (gpuKeptCount + fresh > gpuKeptCapacity)
    {
        size_t capacity = gpuKeptCapacity ? gpuKeptCapacity : 64;
        while (capacity < gpuKeptCount + fresh)
            capacity *= 2;
        gpuKept = (GpuKeptObject *)gpuTableGrow(gpuKept, gpuKeptCount * sizeof(GpuKeptObject),
                                                capacity * sizeof(GpuKeptObject), &gpuKeptFree);
        gpuKeptCapacity = capacity;
    }

    gpuKeptBlocks = (GpuKeptBlock *)realloc(gpuKeptBlocks, (size_t)(gpuKeptBlockCount + 1) * sizeof(GpuKeptBlock));
    GpuKeptBlock *block = &gpuKeptBlocks[gpuKeptBlockCount];
    block->driver = driver;
    block->bytes = total;
    GPU(driver, gpuAlloc(driver, &block->block, total), "allocating device memory");

    char *staging = (char *)malloc(total);
    GpuKeepContext keep = {objects, count, block->block};
    size_t added = gpuKeptCount;
    for (size_t i = 0; i < count; i++)
    {
        if (objects[i].offset == (size_t)-1)
            continue;
        if (objects[i].elementSize)
            gpuFieldArrayIn(staging + objects[i].offset, block->block + objects[i].offset,
                            (TsArray *)objects[i].host, objects[i].elementSize, gpuKeptDeviceOf, &keep);
        else
        {
            memcpy(staging + objects[i].offset, objects[i].host, objects[i].bytes);
            gpuLinksToDevice(staging + objects[i].offset, objects[i].cls, gpuKeptDeviceOf, &keep);
        }
        GpuKeptObject *kept = &gpuKept[added++];
        kept->host = objects[i].host;
        kept->bytes = objects[i].bytes;
        kept->device = block->block + objects[i].offset;
        kept->block = gpuKeptBlockCount;
        kept->cls = objects[i].cls;
        kept->elementSize = objects[i].elementSize;
    }
    GPU(driver, driver->toDevice(block->block, staging, total), "copying to the device");
    free(staging);
    *bytesIn += total;
    gpuKeptBlockCount++;
    gpuKeptCount = added;
    qsort(gpuKept, gpuKeptCount, sizeof(GpuKeptObject), gpuKeptCompare);
}

// the array of objects the batch keeps, if the CPU has not changed it since (its objects are all kept then)
static GpuKeptArray *gpuKeptArrayCurrent(GpuDriver *driver, TsArray *array)
{
    size_t bytes = (size_t)array->length * sizeof(char *);
    for (int i = 0; i < gpuKeptArrayCount; i++)
    {
        GpuKeptArray *kept = &gpuKeptArrays[i];
        if (kept->host == array)
            return kept->driver == driver && kept->length == array->length &&
                           (!bytes || !memcmp(kept->pointers, array->data, bytes))
                       ? kept
                       : NULL;
    }
    return NULL;
}

// an array of objects the batch keeps, as the GPU's pointers to their copies: its header
static GpuPtr gpuKeptArrayFor(GpuDriver *driver, TsArray *array, size_t *bytesIn)
{
    size_t bytes = (size_t)array->length * sizeof(char *);
    GpuKeptArray *current = gpuKeptArrayCurrent(driver, array);
    if (current)
        return current->header;
    for (int i = 0; i < gpuKeptArrayCount; i++)
    {
        GpuKeptArray *kept = &gpuKeptArrays[i];
        if (kept->host != array)
            continue;
        // the CPU changed it: made again
        gpuWait();
        if (kept->data)
            gpuRelease(kept->driver, kept->data);
        gpuRelease(kept->driver, kept->header);
        free(kept->pointers);
        gpuKeptArrays[i] = gpuKeptArrays[--gpuKeptArrayCount];
        memset(&gpuKeptArrays[gpuKeptArrayCount], 0, sizeof(GpuKeptArray));
        break;
    }

    if (gpuKeptArrayCount == gpuKeptArrayCapacity)
    {
        int capacity = gpuKeptArrayCapacity ? gpuKeptArrayCapacity * 2 : 16;
        gpuKeptArrays = (GpuKeptArray *)gpuTableGrow(gpuKeptArrays, (size_t)gpuKeptArrayCount * sizeof(GpuKeptArray),
                                                     (size_t)capacity * sizeof(GpuKeptArray), &gpuKeptArraysFree);
        gpuKeptArrayCapacity = capacity;
    }

    GpuKeptArray *kept = &gpuKeptArrays[gpuKeptArrayCount++];
    memset(kept, 0, sizeof(*kept));
    kept->host = array;
    kept->length = array->length;
    kept->driver = driver;
    TsArray device = {0, 0, 0};
    if (bytes)
    {
        kept->pointers = (char **)malloc(bytes);
        memcpy(kept->pointers, array->data, bytes);
        GpuPtr *pointers = (GpuPtr *)malloc(bytes);
        for (int64_t i = 0; i < array->length; i++)
        {
            GpuKeptObject *object = kept->pointers[i] ? gpuKeptFind(kept->pointers[i]) : NULL;
            pointers[i] = object ? object->device : 0;
        }
        GPU(driver, gpuAlloc(driver, &kept->data, bytes), "allocating device memory");
        GPU(driver, driver->toDevice(kept->data, pointers, bytes), "copying to the device");
        free(pointers);
        *bytesIn += bytes;
        device.data = (void *)(uintptr_t)kept->data;
        device.length = device.capacity = array->length;
    }
    GPU(driver, gpuAlloc(driver, &kept->header, sizeof(TsArray)), "allocating device memory");
    GPU(driver, driver->toDevice(kept->header, &device, sizeof(TsArray)), "copying to the device");
    return kept->header;
}

// at the end of the batch: the fields back into the objects, a block at a time, and the GPU's memory freed
static int gpuKeptDeviceCompare(const void *a, const void *b)
{
    const GpuKeptObject *x = *(const GpuKeptObject *const *)a;
    const GpuKeptObject *y = *(const GpuKeptObject *const *)b;
    return x->device < y->device ? -1 : x->device > y->device ? 1 : 0;
}

// a kept object by its copy's address (`context`: the kept objects sorted by it)
static char *gpuKeptHostOf(GpuPtr device, void *context)
{
    GpuKeptObject **byDevice = (GpuKeptObject **)context;
    size_t low = 0, high = gpuKeptCount;
    while (low < high)
    {
        size_t middle = (low + high) / 2;
        if (byDevice[middle]->device < device)
            low = middle + 1;
        else
            high = middle;
    }
    return low < gpuKeptCount && byDevice[low]->device == device ? byDevice[low]->host : NULL;
}

static size_t gpuKeptObjectsRelease(int *objectCount)
{
    size_t bytesOut = 0;
    *objectCount = (int)gpuKeptCount;
    GpuKeptObject **byDevice = (GpuKeptObject **)malloc((gpuKeptCount ? gpuKeptCount : 1) * sizeof(GpuKeptObject *));
    for (size_t i = 0; i < gpuKeptCount; i++)
        byDevice[i] = &gpuKept[i];
    qsort(byDevice, gpuKeptCount, sizeof(GpuKeptObject *), gpuKeptDeviceCompare);
    for (int b = 0; b < gpuKeptBlockCount; b++)
    {
        GpuKeptBlock *block = &gpuKeptBlocks[b];
        GpuDriver *driver = block->driver;
        if (driver->makeCurrent)
            GPU(driver, driver->makeCurrent(), "making the GPU current");
        char *staging = (char *)malloc(block->bytes);
        GPU(driver, driver->toHost(staging, block->block, block->bytes), "copying from the device");
        for (size_t i = 0; i < gpuKeptCount; i++)
            if (gpuKept[i].block == b)
            {
                char *copy = staging + (gpuKept[i].device - block->block);
                if (gpuKept[i].elementSize)
                {
                    gpuFieldArrayOut(copy, (TsArray *)gpuKept[i].host, gpuKept[i].bytes, gpuKept[i].elementSize,
                                     gpuKeptHostOf, byDevice);
                    continue;
                }
                gpuLinksToHost(copy, gpuKept[i].host, gpuKept[i].cls, gpuKeptHostOf, byDevice);
                memcpy(gpuKept[i].host, copy, gpuKept[i].bytes);
            }
        free(staging);
        bytesOut += block->bytes;
        gpuRelease(driver, block->block);
    }
    for (int i = 0; i < gpuKeptArrayCount; i++)
    {
        GpuKeptArray *kept = &gpuKeptArrays[i];
        if (kept->driver->makeCurrent)
            GPU(kept->driver, kept->driver->makeCurrent(), "making the GPU current");
        if (kept->data)
            gpuRelease(kept->driver, kept->data);
        gpuRelease(kept->driver, kept->header);
        free(kept->pointers);
    }
    // the objects are the collector's again
    if (gpuKept)
        memset(gpuKept, 0, gpuKeptCount * sizeof(GpuKeptObject));
    if (gpuKeptArrays)
        memset(gpuKeptArrays, 0, (size_t)gpuKeptArrayCount * sizeof(GpuKeptArray));
    gpuKeptCount = 0;
    gpuKeptArrayCount = 0;
    free(byDevice);
    free(gpuKeptBlocks);
    gpuKeptBlocks = NULL;
    gpuKeptBlockCount = 0;
    return bytesOut;
}

// an object's copy in a launch's block, and back (`context`: the launch's GpuObjects)
static GpuPtr gpuLaunchDeviceOf(char *host, void *context);
static char *gpuLaunchHostOf(GpuPtr device, void *context);

// the objects the arguments name, each once, copied to the GPU
static void gpuObjectsIn(GpuDriver *driver, GpuObjects *set, int32_t argc, const int32_t *kinds, const int64_t *argv,
                         const GpuVtable *vtables, int32_t vtableCount)
{
    // in a batch, an argument whose objects it holds already, unchanged, adds none (an array of a million objects
    // is not gone through again each launch)
    char coveredStack[16] = {0};
    char *covered = argc > 16 ? (char *)calloc((size_t)argc, 1) : coveredStack;
    for (int k = 0; k < argc && gpuKeepingObjects(); k++)
    {
        if (kinds[k] <= 0 || !argv[k])
            continue;
        if (kinds[k] & GPU_OBJECT)
            covered[k] = gpuKeptFind((char *)(intptr_t)argv[k]) != NULL;
        else if (kinds[k] & GPU_OBJECTS)
            covered[k] = gpuKeptArrayCurrent(driver, (TsArray *)(intptr_t)argv[k]) != NULL;
    }

    size_t count = 0;
    for (int k = 0; k < argc; k++)
    {
        if (kinds[k] <= 0 || !argv[k] || covered[k])
            continue;
        if (kinds[k] & GPU_OBJECT)
            count++;
        else if (kinds[k] & GPU_OBJECTS)
            count += (size_t)((TsArray *)(intptr_t)argv[k])->length;
    }

    GpuObject *objects = (GpuObject *)malloc((count ? count : 1) * sizeof(GpuObject));
    size_t found = 0;
    for (int k = 0; k < argc; k++)
    {
        if (kinds[k] <= 0 || !argv[k] || !(kinds[k] & (GPU_OBJECT | GPU_OBJECTS)) || covered[k])
            continue;
        size_t bytes = (size_t)GPU_ARRAY_ELEMENT_SIZE(kinds[k]);
        if (kinds[k] & GPU_OBJECT)
        {
            char *object = (char *)(intptr_t)argv[k];
            const GpuVtable *cls = bytes >= sizeof(void *) ? gpuVtableOf(vtables, vtableCount, object) : NULL;
            objects[found].host = object;
            objects[found].cls = cls;
            objects[found].elementSize = 0;
            objects[found++].bytes = cls && (size_t)cls->bytes > bytes ? (size_t)cls->bytes : bytes;
            continue;
        }
        TsArray *array = (TsArray *)(intptr_t)argv[k];
        for (int64_t i = 0; i < array->length; i++)
        {
            char *object = ((char **)array->data)[i];
            if (!object)
                continue; // null stays null
            const GpuVtable *cls = bytes >= sizeof(void *) ? gpuVtableOf(vtables, vtableCount, object) : NULL;
            objects[found].host = object;
            objects[found].cls = cls;
            objects[found].elementSize = 0;
            objects[found++].bytes = cls && (size_t)cls->bytes > bytes ? (size_t)cls->bytes : bytes;
        }
    }

    if (covered != coveredStack)
        free(covered);

    // each object once, with the most bytes asked of it; 16-byte aligned in the block
    qsort(objects, found, sizeof(GpuObject), gpuObjectCompare);
    size_t unique = 0;
    size_t total = 0;
    for (size_t i = 0; i < found; i++)
    {
        if (unique > 0 && objects[unique - 1].host == objects[i].host)
        {
            if (objects[i].bytes > objects[unique - 1].bytes)
                objects[unique - 1].bytes = objects[i].bytes;
            continue;
        }
        objects[unique++] = objects[i];
    }

    // the objects their fields reach, each once too (a cycle included), but those a batch keeps already
    if (unique)
    {
        size_t capacity = unique;
        size_t seenCapacity = 64;
        while (seenCapacity < unique * 2)
            seenCapacity *= 2;
        char **seen = (char **)calloc(seenCapacity, sizeof(char *));
#define GPU_SEEN_SLOT(p) ((((uintptr_t)(p) >> 4) * 0x9E3779B97F4A7C15ull) & (seenCapacity - 1))
        for (size_t i = 0; i < unique; i++)
        {
            size_t slot = GPU_SEEN_SLOT(objects[i].host);
            while (seen[slot])
                slot = (slot + 1) & (seenCapacity - 1);
            seen[slot] = objects[i].host;
        }
        size_t sorted = unique;
        for (size_t i = 0; i < unique; i++)
        {
            const GpuVtable *cls = objects[i].cls;
            // an array of objects a field holds: its elements are followed as fields are
            TsArray *elements = objects[i].elementSize == GPU_FIELD_OBJECTS ? (TsArray *)objects[i].host : NULL;
            int64_t links = elements ? elements->length : cls && !objects[i].elementSize ? cls->pointerCount : 0;
            for (int64_t f = 0; f < links; f++)
            {
                char *linked;
                size_t elementSize = 0;
                if (elements)
                    linked = ((char **)elements->data)[f];
                else
                {
                    memcpy(&linked, objects[i].host + GPU_FIELD_OFFSET(cls->pointers[f]), sizeof(linked));
                    elementSize = GPU_FIELD_ARRAY(cls->pointers[f]);
                }
                const GpuVtable *linkedClass = elementSize ? NULL : gpuVtableOf(vtables, vtableCount, linked);
                if ((elementSize ? !linked : !linkedClass) || (gpuKeepingObjects() && gpuKeptFind(linked)))
                    continue;
                // an array the batch keeps as an argument already: that copy (gpuKeptDeviceOf)
                if (elementSize && gpuBatchDepth > 0 && gpuCounted)
                    gpuResidentEvict((TsArray *)linked, 0);
                else if (elementSize && gpuBatchDepth > 0)
                {
                    int resident = 0;
                    for (int r = 0; r < gpuResidentCount && !resident; r++)
                        resident = gpuResident[r].host == (TsArray *)linked;
                    if (resident)
                        continue;
                }
                size_t slot = GPU_SEEN_SLOT(linked);
                while (seen[slot] && seen[slot] != linked)
                    slot = (slot + 1) & (seenCapacity - 1);
                if (seen[slot])
                    continue;
                seen[slot] = linked;
                if (unique == capacity)
                {
                    capacity *= 2;
                    objects = (GpuObject *)realloc(objects, capacity * sizeof(GpuObject));
                }
                objects[unique].host = linked;
                objects[unique].cls = linkedClass;
                objects[unique].elementSize = elementSize;
                objects[unique++].bytes =
                    elementSize ? GPU_FIELD_ARRAY_HEADER +
                                      (size_t)((TsArray *)linked)->length * gpuFieldElementBytes(elementSize)
                                : (size_t)linkedClass->bytes;
                // grown past half: again, twice as big
                if (unique * 2 > seenCapacity)
                {
                    size_t grown = seenCapacity * 2;
                    char **again = (char **)calloc(grown, sizeof(char *));
                    for (size_t s = 0; s < seenCapacity; s++)
                    {
                        if (!seen[s])
                            continue;
                        size_t at = ((((uintptr_t)seen[s] >> 4) * 0x9E3779B97F4A7C15ull) & (grown - 1));
                        while (again[at])
                            at = (at + 1) & (grown - 1);
                        again[at] = seen[s];
                    }
                    free(seen);
                    seen = again;
                    seenCapacity = grown;
                }
            }
        }
#undef GPU_SEEN_SLOT
        free(seen);
        if (unique > sorted)
            qsort(objects, unique, sizeof(GpuObject), gpuObjectCompare);
    }

    for (size_t i = 0; i < unique; i++)
    {
        objects[i].offset = total;
        total += (objects[i].bytes + 15) & ~(size_t)15;
    }

    set->objects = objects;
    set->count = unique;
    set->bytes = total;
    set->staging = NULL;
    set->block = 0;
    set->kept = gpuKeepingObjects();
    if (set->kept)
    {
        size_t bytesIn = 0;
        gpuKeepObjects(driver, objects, unique, &bytesIn);
        set->bytes = bytesIn;
        return;
    }
    if (!total)
        return;
    set->staging = (char *)malloc(total);
    GPU(driver, gpuAlloc(driver, &set->block, total), "allocating device memory");
    for (size_t i = 0; i < unique; i++)
    {
        if (objects[i].elementSize)
        {
            gpuFieldArrayIn(set->staging + objects[i].offset, set->block + objects[i].offset,
                            (TsArray *)objects[i].host, objects[i].elementSize, gpuLaunchDeviceOf, set);
            continue;
        }
        memcpy(set->staging + objects[i].offset, objects[i].host, objects[i].bytes);
        gpuLinksToDevice(set->staging + objects[i].offset, objects[i].cls, gpuLaunchDeviceOf, set);
    }
    GPU(driver, driver->toDevice(set->block, set->staging, total), "copying to the device");
}

// the GPU's copy of an object (0 for null)
static GpuPtr gpuObjectOnDevice(const GpuObjects *set, char *host)
{
    if (!host)
        return 0;
    if (set->kept)
    {
        GpuKeptObject *kept = gpuKeptFind(host);
        return kept ? kept->device : 0;
    }
    size_t low = 0, high = set->count;
    while (low < high)
    {
        size_t middle = (low + high) / 2;
        if (set->objects[middle].host < host)
            low = middle + 1;
        else
            high = middle;
    }
    return set->block + set->objects[low].offset;
}

static GpuPtr gpuLaunchDeviceOf(char *host, void *context)
{
    const GpuObjects *set = (const GpuObjects *)context;
    size_t low = 0, high = set->count;
    while (low < high)
    {
        size_t middle = (low + high) / 2;
        if (set->objects[middle].host < host)
            low = middle + 1;
        else
            high = middle;
    }
    return low < set->count && set->objects[low].host == host ? set->block + set->objects[low].offset : 0;
}

// the objects are in the block as they are sorted, so their offsets are too
static char *gpuLaunchHostOf(GpuPtr device, void *context)
{
    const GpuObjects *set = (const GpuObjects *)context;
    if (device < set->block || device >= set->block + set->bytes)
        return NULL;
    size_t offset = (size_t)(device - set->block);
    size_t low = 0, high = set->count;
    while (low < high)
    {
        size_t middle = (low + high) / 2;
        if (set->objects[middle].offset < offset)
            low = middle + 1;
        else
            high = middle;
    }
    return low < set->count && set->objects[low].offset == offset ? set->objects[low].host : NULL;
}

// Math.random() in a kernel (tslang/gpu.cpp's lowerRandom): the launch's seed, its kernel's last argument; each
// launch has another, from a counter started by the clock and an address of the program's
#define GPU_ARG_SEED (-3)

#if defined(_MSC_VER)
#define GPU_THREAD_LOCAL __declspec(thread)
#else
#define GPU_THREAD_LOCAL __thread
#endif

// a counter per thread (seeded from the clock and its own address), so launches from two threads never share a
// seed; gpuSeed(s) sets it, and the launches after it get the same seeds each run
static GPU_THREAD_LOCAL uint64_t gpuSeedCounter;
static GPU_THREAD_LOCAL int gpuSeedSet;

// Whether the launch writes every element of array argument k (GPU_ARRAY_WRITES_ALL, a thread for each), so that
// in gpuBatch its first copy need not be copied in: not when another argument of the launch shares its storage,
// which gpuBatch gives the same copy on the GPU (or a view of it), and which the kernel would read before it is
// written.
static int gpuOverwrites(int32_t n, int32_t argc, const int32_t *kinds, const int64_t *argv, int k)
{
    const TsArray *array = (const TsArray *)(intptr_t)argv[k];
    if (!(kinds[k] & GPU_ARRAY_WRITES_ALL) || !array)
        return 0;
    // the indices the launch covers: its n; gpuReduce's count (its threads take many each); a grid's w * h when the
    // kernel's width parameter is the grid's width
    int64_t covered = n;
    int slot = GPU_ARRAY_WRITES_SLOT(kinds[k]);
    if (slot >= argc)
        return 0;
    if (slot >= 0 && (kinds[k] & GPU_ARRAY_WRITES_GRID))
    {
        if (argv[slot] != argv[0])
            return 0;
    }
    else if (slot >= 0)
        covered = argv[slot];
    if (covered < array->length)
        return 0;
    const char *from = (const char *)array->data;
    const char *to = from + (size_t)array->length * (size_t)GPU_ARRAY_ELEMENT_SIZE(kinds[k]);
    for (int j = 0; j < argc; j++)
    {
        if (j == k || kinds[j] <= 0 || (kinds[j] & (GPU_OBJECT | GPU_ARRAY_DEVICE)) || !argv[j])
            continue;
        const TsArray *other = (const TsArray *)(intptr_t)argv[j];
        if (other == array)
            return 0;
        size_t elementSize = (kinds[j] & GPU_OBJECTS) ? sizeof(void *) : (size_t)GPU_ARRAY_ELEMENT_SIZE(kinds[j]);
        const char *otherFrom = (const char *)other->data;
        const char *otherTo = otherFrom + (size_t)other->length * elementSize;
        if (otherFrom < to && from < otherTo)
            return 0;
    }
    return 1;
}

static uint64_t gpuNextSeed(void)
{
    if (!gpuSeedSet)
    {
        gpuSeedCounter =
            (uint64_t)(gpuNow() * 1e6) ^ ((uint64_t)(uintptr_t)&gpuSeedCounter << 16) ^ 0x2545F4914F6CDD1Dull;
        gpuSeedSet = 1;
    }
    uint64_t z = (gpuSeedCounter += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// gpuSeed(s) (MLIRGenImpl's mlirGenGpuSync): the seeds of this thread's launches from here on
TSLANG_GPU_EXPORT void __tslang_gpu_seed(int64_t seed)
{
    gpuSeedCounter = (uint64_t)seed;
    gpuSeedSet = 1;
}

// the copy of an array a field of the launch's objects holds (0: none holds it)
static GpuPtr gpuFieldArrayOnDevice(const GpuObjects *set, char *host)
{
    if (set->kept)
    {
        GpuKeptObject *kept = gpuKeptFind(host);
        return kept && kept->elementSize ? kept->device : 0;
    }
    size_t low = 0, high = set->count;
    while (low < high)
    {
        size_t middle = (low + high) / 2;
        if (set->objects[middle].host < host)
            low = middle + 1;
        else
            high = middle;
    }
    return low < set->count && set->objects[low].host == host && set->objects[low].elementSize
               ? set->block + set->objects[low].offset
               : 0;
}

// the fields back into the objects, after the kernel ran
static void gpuObjectsOut(GpuDriver *driver, GpuObjects *set, size_t *bytesOut)
{
    if (set->bytes && !set->kept)
    {
        GPU(driver, driver->toHost(set->staging, set->block, set->bytes), "copying from the device");
        for (size_t i = 0; i < set->count; i++)
        {
            char *copy = set->staging + set->objects[i].offset;
            if (set->objects[i].elementSize)
            {
                gpuFieldArrayOut(copy, (TsArray *)set->objects[i].host, set->objects[i].bytes,
                                 set->objects[i].elementSize, gpuLaunchHostOf, set);
                continue;
            }
            gpuLinksToHost(copy, set->objects[i].host, set->objects[i].cls, gpuLaunchHostOf, set);
            memcpy(set->objects[i].host, copy, set->objects[i].bytes);
        }
        *bytesOut += set->bytes;
        gpuRelease(driver, set->block);
    }
    free(set->staging);
    free(set->objects);
}

// shape: a kernel's own block, { block x, y, z, blocks in x, y, z } (tslang/gpu.cpp works out the blocks that
// cover its grid); null for blocks of 256, as many as cover n
TSLANG_GPU_EXPORT void __tslang_gpu_run(const TsGpuImage *images, int32_t imageCount, const char *kernelName, int32_t n,
                                        int32_t argc, const int32_t *kinds, const int64_t *argv, const int32_t *shape)
{
    // the kernel prints: it is waited for, and its prints replayed (taken here, so that no other launch has it)
    GpuPrintReplay printReplay = gpuPrintNext;
    gpuPrintNext = NULL;
    const GpuVtable *vtables = gpuVtablesNext;
    int32_t vtableCount = gpuVtablesNextCount;
    gpuVtablesNext = NULL;
    // -mm=rc: what the batch may hold of this launch's arrays (__tslang_gpu_hold)
    GpuHold holds[GPU_HOLDS_MAX];
    int holdCount = gpuHoldsNextCount;
    memcpy(holds, gpuHoldsNext, (size_t)holdCount * sizeof(GpuHold));
    gpuHoldsNextCount = 0;
    // and a launch of class objects copies its arrays by itself, those the batch holds back first
    int copiesAll = gpuCounted && gpuBatchDepth > 0 && gpuHasObjects(argc, kinds);
    if (copiesAll)
        for (int k = 0; k < argc; k++)
            if (kinds[k] > 0 && argv[k] && !(kinds[k] & (GPU_OBJECT | GPU_OBJECTS | GPU_ARRAY_DEVICE)))
                gpuResidentEvict((TsArray *)(intptr_t)argv[k], (kinds[k] & GPU_ARRAY_VIEW) != 0);
    if (n <= 0)
        return;
    unsigned block[3] = {256, 1, 1};
    // unsigned: n + 255 is past INT32_MAX for an n near it
    unsigned grid[3] = {((uint32_t)n + 255u) / 256u, 1, 1};
    if (shape)
    {
        for (int d = 0; d < 3; d++)
        {
            if (shape[d] <= 0 || shape[3 + d] <= 0)
                return;
            block[d] = (unsigned)shape[d];
            grid[d] = (unsigned)shape[3 + d];
        }
    }

    int profile = gpuProfile();
    double start = profile ? gpuNow() : 0;

    void *module = NULL;
    GpuDriver *driver = gpuChoose(images, imageCount, &module);
    if (driver->makeCurrent)
        GPU(driver, driver->makeCurrent(), "making the GPU current");
    if (vtables)
        gpuVtablesWrite(driver, module, vtables, vtableCount);

    // the kernel, found once per (module, entry): the entry's name is the program's constant, so its address is
    // the key
    static struct
    {
        void *module;
        const char *name;
        void *fn;
    } found[64];
    static int foundCount;
    void *fn = NULL;
    for (int i = 0; i < foundCount && !fn; i++)
        if (found[i].module == module && found[i].name == kernelName)
            fn = found[i].fn;
    if (!fn)
    {
        GPU(driver, driver->getFunction(&fn, module, kernelName), "finding the kernel");
        if (foundCount < 64)
        {
            found[foundCount].module = module;
            found[foundCount].name = kernelName;
            found[foundCount++].fn = fn;
        }
    }
    double chosen = profile ? gpuNow() : 0;

    // kernel params: n, then one per argument (a device header pointer for an array)
    // (on the stack for up to 15 arguments: a launch is a few microseconds, and these were a good part of it)
    enum { GPU_STACK_ARGS = 16 };
    int64_t slotsStack[GPU_STACK_ARGS] = {0};
    void *paramsStack[GPU_STACK_ARGS] = {0};
    GpuPtr dataStack[GPU_STACK_ARGS] = {0};
    GpuPtr headersStack[GPU_STACK_ARGS] = {0};
    size_t sizesStack[GPU_STACK_ARGS] = {0};
    char residentStack[GPU_STACK_ARGS] = {0};
    int onHeap = argc + 1 > GPU_STACK_ARGS;
    int64_t *slots = onHeap ? (int64_t *)calloc((size_t)argc + 1, sizeof(int64_t)) : slotsStack;
    void **params = onHeap ? (void **)calloc((size_t)argc + 1, sizeof(void *)) : paramsStack;
    GpuPtr *data = onHeap ? (GpuPtr *)calloc((size_t)argc + 1, sizeof(GpuPtr)) : dataStack;
    GpuPtr *headers = onHeap ? (GpuPtr *)calloc((size_t)argc + 1, sizeof(GpuPtr)) : headersStack;
    size_t *sizes = onHeap ? (size_t *)calloc((size_t)argc + 1, sizeof(size_t)) : sizesStack;
    // in a batch, the GPU's copies the batch keeps (not freed here)
    char *resident = onHeap ? (char *)calloc((size_t)argc + 1, 1) : residentStack;
    size_t bytesIn = 0;
    size_t bytesOut = 0;
    // an array (or class object) a row of launches keeps on the GPU
    int rowKept = 0;

    int32_t count = n;
    params[0] = &count;
    sizes[0] = sizeof(count);
    GpuObjects objects = {0};
    int hasObjects = gpuHasObjects(argc, kinds);
    if (hasObjects)
    {
        gpuObjectsIn(driver, &objects, argc, kinds, argv, vtables, vtableCount);
        bytesIn += objects.bytes;
        rowKept = objects.kept;
    }
    for (int k = 0; k < argc; k++)
    {
        slots[k] = argv[k];
        if (kinds[k] == GPU_ARG_SEED)
            slots[k] = (int64_t)gpuNextSeed();
        else if (kinds[k] > 0 && (kinds[k] & GPU_OBJECT))
        {
            slots[k] = (int64_t)gpuObjectOnDevice(&objects, (char *)(intptr_t)argv[k]);
            resident[k] = objects.kept;
        }
        else if (kinds[k] > 0 && (kinds[k] & GPU_OBJECTS) && objects.kept && argv[k])
        {
            // in a batch: the array the batch keeps
            slots[k] = (int64_t)gpuKeptArrayFor(driver, (TsArray *)(intptr_t)argv[k], &bytesIn);
            resident[k] = 1;
        }
        else if (kinds[k] > 0 && (kinds[k] & GPU_OBJECTS))
        {
            // the objects' pointers, now to their copies on the GPU
            TsArray *array = (TsArray *)(intptr_t)argv[k];
            TsArray device = {0, 0, 0};
            if (array && array->length > 0)
            {
                size_t bytes = (size_t)array->length * sizeof(GpuPtr);
                GpuPtr *pointers = (GpuPtr *)malloc(bytes);
                for (int64_t i = 0; i < array->length; i++)
                    pointers[i] = gpuObjectOnDevice(&objects, ((char **)array->data)[i]);
                GPU(driver, gpuAlloc(driver, &data[k], bytes), "allocating device memory");
                GPU(driver, driver->toDevice(data[k], pointers, bytes), "copying to the device");
                free(pointers);
                bytesIn += bytes;
                device.data = (void *)(uintptr_t)data[k];
                device.length = device.capacity = array->length;
            }
            GPU(driver, gpuAlloc(driver, &headers[k], sizeof(TsArray)), "allocating device memory");
            GPU(driver, driver->toDevice(headers[k], &device, sizeof(TsArray)), "copying to the device");
            slots[k] = (int64_t)headers[k];
        }
        else if (kinds[k] > 0 && hasObjects && argv[k] && !(kinds[k] & GPU_ARRAY_VIEW) &&
                 gpuFieldArrayOnDevice(&objects, (char *)(intptr_t)argv[k]))
        {
            // an array a field of the launch's objects holds as well: that copy, which comes back with them
            slots[k] = (int64_t)gpuFieldArrayOnDevice(&objects, (char *)(intptr_t)argv[k]);
            resident[k] = 1;
        }
        else if (kinds[k] > 0 && (kinds[k] & GPU_ARRAY_DEVICE))
        {
            // a GpuArray: the GPU's own header, as it is (made on this GPU)
            GpuArray *array = gpuArrayCheck((void *)(intptr_t)argv[k], kernelName);
            if (array->driver != driver)
            {
                fprintf(stderr, "tslang gpu: %s was given a GpuArray made on another GPU (%s, the kernel runs on %s)\n",
                        kernelName, array->driver->name, driver->name);
                exit(1);
            }
            slots[k] = (int64_t)array->header;
            resident[k] = 1;
        }
        else if (kinds[k] > 0 && gpuBatchDepth > 0 && argv[k] && !(kinds[k] & GPU_ARRAY_PER_LAUNCH) &&
                 (!gpuCounted || (!copiesAll && gpuHoldOf(holds, holdCount, (const void *)(intptr_t)argv[k]))) &&
                 !((kinds[k] & GPU_ARRAY_VIEW) && ((TsArray *)(intptr_t)argv[k])->length == 0))
        {
            rowKept = 1;
            GpuResident *kept = gpuResidentFor(driver, (TsArray *)(intptr_t)argv[k],
                                               (size_t)GPU_ARRAY_ELEMENT_SIZE(kinds[k]),
                                               (kinds[k] & GPU_ARRAY_VIEW) != 0,
                                               gpuOverwrites(n, argc, kinds, argv, k), &bytesIn,
                                               gpuCounted ? gpuHoldOf(holds, holdCount, (const void *)(intptr_t)argv[k])
                                                          : NULL);
            if (!(kinds[k] & GPU_ARRAY_READ_ONLY))
                kept->written = 1;
            slots[k] = (int64_t)kept->header;
            resident[k] = 1;
        }
        else if (kinds[k] > 0)
        {
            TsArray *array = (TsArray *)(intptr_t)argv[k];
            TsArray device = {0, 0, 0};
            if (array && array->length > 0)
            {
                size_t bytes = (size_t)array->length * (size_t)GPU_ARRAY_ELEMENT_SIZE(kinds[k]);
                GPU(driver, gpuAlloc(driver, &data[k], bytes), "allocating device memory");
                // copied in unless the kernel writes every element (one per thread, and a thread for each)
                if (!gpuOverwrites(n, argc, kinds, argv, k))
                {
                    GPU(driver, driver->toDevice(data[k], array->data, bytes), "copying to the device");
                    bytesIn += bytes;
                }
                device.data = (void *)(uintptr_t)data[k];
                device.length = device.capacity = array->length;
            }
            GPU(driver, gpuAlloc(driver, &headers[k], sizeof(TsArray)), "allocating device memory");
            GPU(driver, driver->toDevice(headers[k], &device, sizeof(TsArray)), "copying to the device");
            slots[k] = (int64_t)headers[k];
        }
        params[k + 1] = &slots[k];
        // an i32 (or an f32's bits) is 4 bytes, everything else (a pointer, an f64, an i64) 8
        sizes[k + 1] = kinds[k] == 0 ? 4 : 8;
    }
    double copiedIn = profile ? gpuNow() : 0;

    GPU(driver, driver->launch(fn, grid, block, argc + 1, params, sizes), "launching the kernel");
    // arrays copied for this launch alone (to copy back, or to free) wait for the kernel; a launch whose arrays all
    // stay on the GPU returns while it runs (gpuWait above)
    int copied = 0;
    for (int k = 0; k < argc; k++)
        copied |= kinds[k] > 0 && !resident[k];
    // a launch in a row (not inside a gpuBatch) waits for its kernel when the row keeps its arrays: its fault is then
    // reported by its name, as without the row; one of GpuArrays alone does not wait, as without it
    int rowWaits = rowKept && gpuLaunchesDepth > 0 && gpuBatchDepth == gpuLaunchesDepth;
    if (copied || printReplay || gpuSyncEachLaunch() || rowWaits)
    {
        GPU(driver, driver->synchronize(), "running the kernel");
        // what it printed, before a fault it had
        if (printReplay)
            gpuPrintReplay(driver, module, printReplay, kernelName);
        // the kernels queued before it ran too: a fault is this one's, or one of theirs
        int queued = gpuPending == driver && gpuQueuedCount > 0;
        if (queued)
        {
            gpuQueuedKernel = kernelName;
            gpuQueuedCount++;
        }
        if (gpuFaultReport(driver, queued ? NULL : kernelName))
            exit(1);
        if (gpuPending == driver)
        {
            gpuPending = NULL;
            gpuQueuedCount = 0;
        }
    }
    else
    {
        gpuLaunched(driver, kernelName);
    }
    double ran = profile ? gpuNow() : 0;

    if (hasObjects)
    {
        gpuObjectsOut(driver, &objects, &bytesOut);
        gpuRelinksCount();
    }
    for (int k = 0; k < argc; k++)
    {
        if (kinds[k] <= 0 || resident[k] || (kinds[k] & GPU_OBJECT))
            continue;
        TsArray *array = (TsArray *)(intptr_t)argv[k];
        if (data[k])
        {
            // an array of objects: the objects came back above, and its pointers are the GPU's
            if (!(kinds[k] & (GPU_ARRAY_READ_ONLY | GPU_OBJECTS)))
            {
                size_t bytes = (size_t)array->length * (size_t)GPU_ARRAY_ELEMENT_SIZE(kinds[k]);
                GPU(driver, driver->toHost(array->data, data[k], bytes), "copying from the device");
                bytesOut += bytes;
            }
            gpuRelease(driver, data[k]);
        }
        gpuRelease(driver, headers[k]);
    }

    if (profile)
    {
        double end = gpuNow();
        gpuProfileAdd(kernelName, chosen - start, copiedIn - chosen, (double)bytesIn, ran - copiedIn, end - ran,
                      (double)bytesOut);
        if (gpuProfileLines())
            fprintf(stderr,
                "tslang gpu: %s n=%d: start %.3f ms, in %.3f ms (%.1f MB), kernel %.3f ms, out %.3f ms (%.1f MB)\n",
                kernelName, n, chosen - start, copiedIn - chosen, bytesIn / 1e6, ran - copiedIn, end - ran,
                bytesOut / 1e6);
    }

    if (onHeap)
    {
        free(slots);
        free(params);
        free(data);
        free(headers);
        free(sizes);
        free(resident);
    }
}
