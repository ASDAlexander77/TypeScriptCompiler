// npuMatMul's runtime (docs/npu.md): a matrix product of f16 matrices on an NPU, through Level Zero's graph
// extension (the NPU driver's "ZE_extension_graph"), with no OpenVINO. An NPU runs graphs of operations, not
// kernels: each product's shape is a graph of its own (OpenVINO IR's Parameter, MatMul, Result, written here as
// text), which the compiler inside the driver compiles. Compiling takes 0.1 to 10 s, so a compiled graph is kept for
// the run, and its native blob on disk for the next runs (TSLANG_NPU_CACHE).
//
// Level Zero's loader takes the flags of the FIRST zeInit in the process: GPU-only there would hide the NPU from this
// file, and NPU-only would hide the GPU from GpuRuntime.c, so both call zeInit(0) and pick their devices by type.
//
// The headers are not needed: the few structures used are declared here, as GpuRuntime.c declares its own
// (level-zero's ze_api.h and intel/level-zero-npu-extensions' ze_graph_ext.h are where they come from).

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define TSLANG_NPU_EXPORT
static void *npuLoad(const char *name) { return (void *)LoadLibraryA(name); }
static void *npuSym(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
static const char *npuLoaderName = "ze_loader.dll";
static CRITICAL_SECTION npuLock;
static INIT_ONCE npuLockOnce = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK npuLockInit(PINIT_ONCE once, PVOID parameter, PVOID *context)
{
    (void)once;
    (void)parameter;
    (void)context;
    InitializeCriticalSection(&npuLock);
    return TRUE;
}
static void npuEnter(void)
{
    InitOnceExecuteOnce(&npuLockOnce, npuLockInit, NULL, NULL);
    EnterCriticalSection(&npuLock);
}
static void npuLeave(void) { LeaveCriticalSection(&npuLock); }
static double npuNow(void)
{
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)frequency.QuadPart;
}
#else
#include <dlfcn.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#define TSLANG_NPU_EXPORT __attribute__((visibility("default")))
static void *npuLoad(const char *name) { return dlopen(name, RTLD_NOW); }
static void *npuSym(void *lib, const char *name) { return dlsym(lib, name); }
static const char *npuLoaderName = "libze_loader.so.1";
// (taken again by the thread that has it, as Windows' critical section: an NpuArray released within a call)
static pthread_mutex_t npuLock;
static pthread_once_t npuLockOnce = PTHREAD_ONCE_INIT;
static void npuLockInit(void)
{
    pthread_mutexattr_t attributes;
    pthread_mutexattr_init(&attributes);
    pthread_mutexattr_settype(&attributes, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&npuLock, &attributes);
    pthread_mutexattr_destroy(&attributes);
}
static void npuEnter(void)
{
    pthread_once(&npuLockOnce, npuLockInit);
    pthread_mutex_lock(&npuLock);
}
static void npuLeave(void) { pthread_mutex_unlock(&npuLock); }
static double npuNow(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
#endif

typedef int NpuResult; // ze_result_t: 0 is success

#if defined(_MSC_VER)
#define NPU_THREAD_LOCAL __declspec(thread)
#else
#define NPU_THREAD_LOCAL __thread
#endif

typedef struct
{
    void *data;
    int64_t length;
    int64_t capacity;
} TsArray;

// ---- Level Zero (ze_api.h)

enum
{
    ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES = 0x1,
    ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES = 0x3,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x6,
    ZE_STRUCTURE_TYPE_CONTEXT_DESC = 0xd,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = 0xe,
    ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC = 0xf,
    ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC = 0x16,
    ZE_DEVICE_TYPE_VPU = 5,
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE = 1,
};

typedef struct
{
    int stype;
    void *pNext;
    uint8_t uuid[16];
    uint32_t driverVersion;
} ze_driver_properties_t;

typedef struct
{
    int stype;
    void *pNext;
    int type;
    uint8_t rest[1024]; // ze_device_properties_t's other fields (its name, char[256], is at 92 into these)
} ze_device_properties_head_t;

typedef struct
{
    int stype;
    void *pNext;
    uint32_t flags;
    size_t maxMemoryFillPatternSize;
    uint32_t numQueues;
} ze_command_queue_group_properties_t;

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
    uint32_t commandQueueGroupOrdinal;
    uint32_t flags;
} ze_command_list_desc_t;

typedef struct
{
    int stype;
    const void *pNext;
    uint32_t flags;
} ze_host_mem_alloc_desc_t;

typedef struct
{
    char name[256];
    uint32_t version;
} ze_driver_extension_properties_t;

// ---- the graph extension (ze_graph_ext.h)

#define ZE_MAKE_VERSION(major, minor) (((major) << 16) | ((minor) & 0x0000ffff))

enum
{
    ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES = 0x1,
    ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES = 0x3,
    ZE_STRUCTURE_TYPE_GRAPH_DESC_2 = 0xE,
    ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2 = 0x10,
    ZE_GRAPH_FORMAT_NATIVE = 0x1,
    ZE_GRAPH_FORMAT_NGRAPH_LITE = 0x2,
    ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE = 0x1,
    ZE_GRAPH_STAGE_INITIALIZE = 0x2,
};

typedef struct
{
    uint16_t major;
    uint16_t minor;
} ze_graph_compiler_version_info_t;

typedef struct
{
    int stype;
    void *pNext;
    uint32_t graphExtensionVersion;
    ze_graph_compiler_version_info_t compilerVersion;
    uint32_t graphFormatsSupported;
    uint32_t maxOVOpsetVersionSupported;
} ze_device_graph_properties_t;

typedef struct
{
    int stype;
    void *pNext;
    int format;
    size_t inputSize;
    const uint8_t *pInput;
    const char *pBuildFlags;
    uint32_t flags;
} ze_graph_desc_2_t;

typedef struct
{
    int stype;
    void *pNext;
    uint32_t numGraphArgs;
} ze_graph_properties_t;

typedef struct
{
    int stype;
    void *pNext;
    uint32_t numGraphArgs;
    int initStageRequired;
} ze_graph_properties_2_t;

typedef void *ze_handle;

// the extension's table, in its order, up to version 1.8 (what is used here)
typedef struct
{
    // 1.0
    NpuResult (*pfnCreate)(ze_handle, ze_handle, const void *, ze_handle *);
    NpuResult (*pfnDestroy)(ze_handle graph);
    NpuResult (*pfnGetProperties)(ze_handle graph, ze_graph_properties_t *);
    void *pfnGetArgumentProperties;
    NpuResult (*pfnSetArgumentValue)(ze_handle graph, uint32_t index, const void *value);
    NpuResult (*pfnAppendGraphInitialize)(ze_handle list, ze_handle graph, ze_handle event, uint32_t waitCount,
                                          ze_handle *waits);
    NpuResult (*pfnAppendGraphExecute)(ze_handle list, ze_handle graph, ze_handle profiling, ze_handle event,
                                       uint32_t waitCount, ze_handle *waits);
    NpuResult (*pfnGetNativeBinary)(ze_handle graph, size_t *size, uint8_t *binary);
    NpuResult (*pfnDeviceGetGraphProperties)(ze_handle device, ze_device_graph_properties_t *);
    // 1.1
    void *pfnGraphGetArgumentMetadata;
    void *pfnGetArgumentProperties2;
    // 1.2
    void *pfnGetArgumentProperties3;
    // 1.3
    void *pfnQueryNetworkCreate;
    void *pfnQueryNetworkDestroy;
    void *pfnQueryNetworkGetSupportedLayers;
    // 1.4
    NpuResult (*pfnBuildLogGetString)(ze_handle graph, uint32_t *size, char *log);
    // 1.5
    NpuResult (*pfnCreate2)(ze_handle context, ze_handle device, const ze_graph_desc_2_t *desc, ze_handle *graph);
    void *pfnQueryNetworkCreate2;
    void *pfnQueryContextMemory;
    // 1.6
    void *pfnDeviceGetGraphProperties2;
    // 1.7
    void *pfnGetNativeBinary2;
    // 1.8
    NpuResult (*pfnGetProperties2)(ze_handle graph, ze_graph_properties_2_t *);
    NpuResult (*pfnGraphInitialize)(ze_handle graph);
} ze_graph_dditable_ext_t;

static struct
{
    NpuResult (*zeInit)(uint32_t);
    NpuResult (*zeDriverGet)(uint32_t *, ze_handle *);
    NpuResult (*zeDriverGetProperties)(ze_handle, ze_driver_properties_t *);
    NpuResult (*zeDriverGetExtensionProperties)(ze_handle, uint32_t *, ze_driver_extension_properties_t *);
    NpuResult (*zeDriverGetExtensionFunctionAddress)(ze_handle, const char *, void **);
    NpuResult (*zeDeviceGet)(ze_handle, uint32_t *, ze_handle *);
    NpuResult (*zeDeviceGetProperties)(ze_handle, ze_device_properties_head_t *);
    NpuResult (*zeDeviceGetCommandQueueGroupProperties)(ze_handle, uint32_t *, ze_command_queue_group_properties_t *);
    NpuResult (*zeContextCreate)(ze_handle, const ze_context_desc_t *, ze_handle *);
    NpuResult (*zeCommandQueueCreate)(ze_handle, ze_handle, const ze_command_queue_desc_t *, ze_handle *);
    NpuResult (*zeCommandListCreate)(ze_handle, ze_handle, const ze_command_list_desc_t *, ze_handle *);
    NpuResult (*zeCommandListClose)(ze_handle);
    NpuResult (*zeCommandListDestroy)(ze_handle);
    NpuResult (*zeCommandQueueExecuteCommandLists)(ze_handle, uint32_t, ze_handle *, ze_handle);
    NpuResult (*zeCommandQueueSynchronize)(ze_handle, uint64_t);
    NpuResult (*zeMemAllocHost)(ze_handle, const ze_host_mem_alloc_desc_t *, size_t, size_t, void **);
    NpuResult (*zeMemFree)(ze_handle, void *);

    int state; // 0 not tried, 1 ready, -1 unusable (reason)
    const char *reason;
    ze_handle driver, device, context, queue;
    uint32_t ordinal, driverVersion, graphVersion;
    ze_graph_dditable_ext_t *graph;
    ze_device_graph_properties_t properties;
} npu;

// TSLANG_NPU_VERBOSE: 1 what is compiled, loaded and run, 2 the graphs' IR too
static int npuVerbose(void)
{
    const char *value = getenv("TSLANG_NPU_VERBOSE");
    return value && *value ? atoi(value) : 0;
}

static void npuStop(const char *what, NpuResult r)
{
    fprintf(stderr, "tslang npu: %s (Level Zero error 0x%x)\n", what, (unsigned)r);
    exit(1);
}

#define NPU(call, what)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        NpuResult r_ = (call);                                                                                         \
        if (r_ != 0)                                                                                                   \
            npuStop(what, r_);                                                                                         \
    } while (0)

static int npuUnusable(const char *reason)
{
    npu.state = -1;
    npu.reason = reason;
    return 0;
}

#define NPU_SYM(field, name)                                                                                           \
    if (!(*(void **)&npu.field = npuSym(lib, name)))                                                                   \
        return npuUnusable("the Level Zero loader has no " name);

static int npuInit(void)
{
    if (npu.state)
        return npu.state > 0;

    void *lib = npuLoad(npuLoaderName);
    if (!lib)
        return npuUnusable("the Level Zero loader (ze_loader) is not installed");
    NPU_SYM(zeInit, "zeInit");
    NPU_SYM(zeDriverGet, "zeDriverGet");
    NPU_SYM(zeDriverGetProperties, "zeDriverGetProperties");
    NPU_SYM(zeDriverGetExtensionProperties, "zeDriverGetExtensionProperties");
    NPU_SYM(zeDriverGetExtensionFunctionAddress, "zeDriverGetExtensionFunctionAddress");
    NPU_SYM(zeDeviceGet, "zeDeviceGet");
    NPU_SYM(zeDeviceGetProperties, "zeDeviceGetProperties");
    NPU_SYM(zeDeviceGetCommandQueueGroupProperties, "zeDeviceGetCommandQueueGroupProperties");
    NPU_SYM(zeContextCreate, "zeContextCreate");
    NPU_SYM(zeCommandQueueCreate, "zeCommandQueueCreate");
    NPU_SYM(zeCommandListCreate, "zeCommandListCreate");
    NPU_SYM(zeCommandListClose, "zeCommandListClose");
    NPU_SYM(zeCommandListDestroy, "zeCommandListDestroy");
    NPU_SYM(zeCommandQueueExecuteCommandLists, "zeCommandQueueExecuteCommandLists");
    NPU_SYM(zeCommandQueueSynchronize, "zeCommandQueueSynchronize");
    NPU_SYM(zeMemAllocHost, "zeMemAllocHost");
    NPU_SYM(zeMemFree, "zeMemFree");

    // all drivers (see the top): the NPU is the device of type VPU
    if (npu.zeInit(0) != 0)
        return npuUnusable("zeInit failed: no Level Zero driver");
    uint32_t driverCount = 0;
    ze_handle drivers[16];
    if (npu.zeDriverGet(&driverCount, NULL) != 0 || driverCount == 0)
        return npuUnusable("no Level Zero driver");
    if (driverCount > 16)
        driverCount = 16;
    if (npu.zeDriverGet(&driverCount, drivers) != 0)
        return npuUnusable("zeDriverGet failed");
    for (uint32_t d = 0; d < driverCount && !npu.device; d++)
    {
        uint32_t deviceCount = 0;
        ze_handle devices[16];
        if (npu.zeDeviceGet(drivers[d], &deviceCount, NULL) != 0 || deviceCount == 0)
            continue;
        if (deviceCount > 16)
            deviceCount = 16;
        if (npu.zeDeviceGet(drivers[d], &deviceCount, devices) != 0)
            continue;
        for (uint32_t i = 0; i < deviceCount; i++)
        {
            ze_device_properties_head_t properties;
            memset(&properties, 0, sizeof(properties));
            properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            if (npu.zeDeviceGetProperties(devices[i], &properties) == 0 && properties.type == ZE_DEVICE_TYPE_VPU)
            {
                if (npuVerbose())
                    fprintf(stderr, "tslang npu: %.256s\n", (const char *)properties.rest + 92);
                npu.driver = drivers[d];
                npu.device = devices[i];
                break;
            }
        }
    }

    if (!npu.device)
        return npuUnusable("no NPU (Level Zero finds no NPU device)");

    ze_driver_properties_t driverProperties;
    memset(&driverProperties, 0, sizeof(driverProperties));
    driverProperties.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
    if (npu.zeDriverGetProperties(npu.driver, &driverProperties) == 0)
        npu.driverVersion = driverProperties.driverVersion;

    // the graph extension: "ZE_extension_graph", its table as of the version it says
    uint32_t extensionCount = 0;
    if (npu.zeDriverGetExtensionProperties(npu.driver, &extensionCount, NULL) != 0 || extensionCount == 0)
        return npuUnusable("the NPU driver has no extensions");
    ze_driver_extension_properties_t *extensions = calloc(extensionCount, sizeof(*extensions));
    if (!extensions || npu.zeDriverGetExtensionProperties(npu.driver, &extensionCount, extensions) != 0)
    {
        free(extensions);
        return npuUnusable("zeDriverGetExtensionProperties failed");
    }
    for (uint32_t i = 0; i < extensionCount; i++)
        if (strcmp(extensions[i].name, "ZE_extension_graph") == 0)
            npu.graphVersion = extensions[i].version;
    free(extensions);
    // pfnCreate2 (1.5), pfnGetProperties2 and pfnGraphInitialize (1.8)
    if (npu.graphVersion < ZE_MAKE_VERSION(1, 8))
        return npuUnusable("the NPU driver's graph extension is older than 1.8: update the NPU driver");
    if (npu.zeDriverGetExtensionFunctionAddress(npu.driver, "ZE_extension_graph", (void **)&npu.graph) != 0 ||
        !npu.graph)
        return npuUnusable("the NPU driver gives no graph extension table");

    memset(&npu.properties, 0, sizeof(npu.properties));
    npu.properties.stype = ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES;
    if (npu.graph->pfnDeviceGetGraphProperties(npu.device, &npu.properties) != 0)
        return npuUnusable("pfnDeviceGetGraphProperties failed");
    if (!(npu.properties.graphFormatsSupported & ZE_GRAPH_FORMAT_NGRAPH_LITE))
        return npuUnusable("the NPU driver compiles no OpenVINO IR (no compiler in the driver)");
    if (npuVerbose())
        fprintf(stderr, "tslang npu: graph extension %u.%u, compiler %u.%u, driver %u\n", npu.graphVersion >> 16,
                npu.graphVersion & 0xffff, npu.properties.compilerVersion.major, npu.properties.compilerVersion.minor,
                npu.driverVersion);

    ze_context_desc_t contextDesc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, NULL, 0};
    if (npu.zeContextCreate(npu.driver, &contextDesc, &npu.context) != 0)
        return npuUnusable("zeContextCreate failed");

    uint32_t groupCount = 0;
    ze_command_queue_group_properties_t groups[8];
    memset(groups, 0, sizeof(groups));
    for (int i = 0; i < 8; i++)
        groups[i].stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    if (npu.zeDeviceGetCommandQueueGroupProperties(npu.device, &groupCount, NULL) == 0 && groupCount > 0)
    {
        if (groupCount > 8)
            groupCount = 8;
        if (npu.zeDeviceGetCommandQueueGroupProperties(npu.device, &groupCount, groups) == 0)
            for (uint32_t i = 0; i < groupCount; i++)
                if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)
                {
                    npu.ordinal = i;
                    break;
                }
    }

    ze_command_queue_desc_t queueDesc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, NULL, npu.ordinal, 0, 0, 0, 0};
    if (npu.zeCommandQueueCreate(npu.context, npu.device, &queueDesc, &npu.queue) != 0)
        return npuUnusable("zeCommandQueueCreate failed");
    npu.state = 1;
    return 1;
}

// ---- programs: what npuRun's arrow computes (MLIRGenImpl::mlirGenNpuRun), and npuMatMul's product
//
// A program is postfix, its tokens separated by spaces:
//   p<i>             the arrow's i-th input
//   s<k> g<k>        s<k> names the one before k (and leaves it), g<k> is it again: a value used more than once
//                    (npuLaunch's kernel's locals) made once
//   x                the one before dropped (a group's call's result, named and used by g<k> after: npuGroupRun)
//   num              the one before as a number: a condition 1 or 0 (a group's call's result, as it is left alone)
//   c<number>        a constant (an f16 scalar, broadcast)
//   mm<a><b>         matrix product of the two before, <a> and <b> 1 to transpose the first or the second
//   add sub mul div pow max min       element-wise of the two before, broadcast as numpy does
//   neg abs sqrt exp log tanh sigmoid relu floor ceil softmax   of the one before (softmax: along the last axis)
//   gt ge lt le eq ne  a condition (true or false each element) of the two before, broadcast; and or of two
//                    conditions, not of one; sel of three: a condition, then what each element is where it is true
//                    and where false, broadcast. A number where a condition is wanted is one where it is not 0; a
//                    condition where a number is wanted, or left as a result, is 1 or 0
//   conv<sh>,<sw>,<ph>,<pw>,<dh>,<dw>[,<groups>]  2-D convolution of the two before: x [N, C, H, W], filters
//                    [O, C / groups, kh, kw], strides, pads (both sides) and dilations, height then width; in groups
//                    (0: one a channel, depthwise), each group of C / groups channels by O / groups filters
//   gmax gavg  the max or the mean of the one before [N, C, ...] over the axes after N and C, kept as 1s
//   rsum rmean rmax rmin <axis>[,<axis>...]k<0|1>  of the one before along one axis (from the end if negative), k1 keeping it as 1
//   mpool apool <kh>,<kw>,<sh>,<sw>,<ph>,<pw>  max or average pooling of the one before, x [N, C, H, W] (the average
//                    of the window's elements in the input, pads left out)
//   reshape<s0>,<s1>,...  the one before with the sizes given (1 to 5, one of them -1: what the elements leave)
//   transpose<a0>,<a1>,...  the one before with its axes in that order (none given: reversed)
//   cat<axis>n<count>  the count before joined along the axis (from the end if negative); the others' sizes the same
//   slice<axis>,<start>,<end>,<step>  the one before from start to end (not included) every step along the axis;
//                    start and end from the end when negative, clamped to the axis (as Python's), step 1 or more
//   gather<axis>     of the two before: x, and the indices (whole numbers, negative from the end) along the axis;
//                    the result x's sizes with the axis's replaced by the indices'
//   pad<c|e|r|s><value>:<n> or :<b0>,<a0>,<b1>,<a1>,...  the one before padded, n on both sides of every axis or
//                    b before and a after each; constant (value), edge, reflect or symmetric
//   resize<n|l|c><0|1>:<s0>,<s1>,... or x<scale>  the one before resized, the last axes to those sizes, or the
//                    last two (one of a vector) scaled (floored); nearest, linear or cubic, 1 aligning corners
//   scatter<axis>    of the three before: x, the indices (whole numbers, 0 or more) and the updates (x's sizes, the
//                    axis's replaced by the indices'): x with those slices along the axis replaced
//   topk<k>,<axis>,<largest 0|1>,<indices 0|1>  the k largest (or smallest) of the one before along the axis,
//                    sorted, or their indices (as f16)
//   mvn<epsilon>     the one before normalized along its last axis: (x - mean) / sqrt(variance + epsilon)
//   attn<causal 0|1>,<scale>  attention of the three before, q [..., L, d], k [..., S, d], v [..., S, dv]:
//                    softmax(q k^T * scale (+ a causal mask)) v, the scale 1 / sqrt(d) when 0
//   gelu gelutanh    GELU of the one before: exact (erf) or its tanh approximation
//   gn<groups>,<epsilon>,<affine 0|1>  group normalization of x [N, C, ...] (and with affine 1, gamma and beta [C]
//                    after it): each group of C / groups channels normalized together, then times gamma plus beta
//   bn<epsilon>      batch normalization (inference) of the five before: x [N, C, ...], and gamma, beta, mean and
//                    variance [C]: (x - mean) / sqrt(variance + epsilon) * gamma + beta per channel
// The shapes come from the inputs' at the call: the graph is made (and kept) per program and input shapes.

#define NPU_MAX_INPUTS 32 // npuRun's 8, npuLaunch's 32 (its windows, strides, gathers and masks, unrolled loops')
#define NPU_MAX_NODES 1024
#define NPU_MAX_RANK 5  // an input: up to [N, C, D, H, W]
#define NPU_NODE_RANK 6 // a node inside the graph: GroupConvolution's filters [G, O / G, C / G, kd, kh, kw]
#define NPU_MAX_CONCAT 8

typedef struct
{
    const char *type; // OpenVINO's operation, NULL for an input or a constant
    int arity;        // operands: 0 (input, constant), 1, 2, 4 (StridedSlice), 5 (BatchNormInference), up to 8 (Concat)
    int operands[NPU_MAX_CONCAT];  // nodes
    int rank;
    int64_t dims[NPU_NODE_RANK];
    int input;        // an input's number
    float constant;   // an f16 constant's value
    int axisConstant; // a constant of i64 [valueCount] (a reduction's axis, a reshape's sizes, a transpose's order)
    int64_t values[NPU_NODE_RANK];
    int valueCount;
    int transposeA, transposeB;                       // MatMul's
    int64_t axis;                                     // a reduction's (as given, from the end if negative)
    int keepDims;                                     // a reduction's
    int64_t strides[3], pads[3], dilations[3];        // Convolution's (depth,) height, width; pooling's
    int spatial;                                      // a convolution's axes after N and C: 2 or 3
    int64_t kernel[3];                                // pooling's
    float epsilon;                                    // BatchNormInference's
    int integer;                                      // its result i64 (Convert's: a gather's indices)
    char padMode;                                     // Pad's: c(onstant), e(dge), r(eflect), s(ymmetric)
    char resizeMode;                                  // Interpolate's: n(earest), l(inear), c(ubic)
    int alignCorners;                                 // Interpolate's
    int largest;                                      // TopK's: max (1) or min (0)
    int secondOutput; // Convert's of TopK's indices (its second output, i32) to f16
    int sequence;     // a constant i64 of dims[0] numbers, not its values: 1 values[0] + i * values[1]; 2 the places a
                      // symmetric padding of values[1] elements takes, values[0] of it before them
    int64_t padsEnd[3]; // pooling's after the input (pads before it)
    int causalMask;   // a constant f16 [L, S]: 0 where the column is at most the row, -65504 after (attention's)
    int tanhApproximation; // Gelu's
    int boolean;           // a condition: its elements true or false (BOOL), a comparison's, a logical operation's
} NpuNode;

#define NPU_MAX_RESULTS 8

typedef struct
{
    NpuNode nodes[NPU_MAX_NODES];
    int count;
    int inputs;
    int results;                      // the graph's outputs, in order: what the program left
    int resultNodes[NPU_MAX_RESULTS]; // each an operation of its own
    int keptRelus;                    // relus written as a select (npuDropsRelu)
    int64_t line;                     // a line laid out in rows (npuLineOf): its elements, the last row's rest not among
                                      // them; 0 for other programs
    char error[256];
} NpuProgram;

typedef struct
{
    const char *token, *type;
    int arity;
} NpuOperation;

// conditions: comparisons of two numbers, logical operations of conditions, and the select
static const NpuOperation npuConditions[] = {
    {"gt", "Greater", 2}, {"ge", "GreaterEqual", 2}, {"lt", "Less", 2},         {"le", "LessEqual", 2},
    {"eq", "Equal", 2},   {"ne", "NotEqual", 2},     {"and", "LogicalAnd", 2}, {"or", "LogicalOr", 2},
    {"not", "LogicalNot", 1}, {"sel", "Select", 3},  {NULL, NULL, 0}};

static const NpuOperation npuOperations[] = {
    {"add", "Add", 2},         {"sub", "Subtract", 2},  {"mul", "Multiply", 2},   {"div", "Divide", 2},
    {"pow", "Power", 2},       {"max", "Maximum", 2},   {"min", "Minimum", 2},    {"neg", "Negative", 1},
    {"abs", "Abs", 1},         {"sqrt", "Sqrt", 1},     {"exp", "Exp", 1},        {"log", "Log", 1},
    {"tanh", "Tanh", 1},       {"sigmoid", "Sigmoid", 1}, {"relu", "Relu", 1},    {"floor", "Floor", 1},
    {"ceil", "Ceiling", 1},    {"softmax", "Softmax", 1}, {NULL, NULL, 0}};

// reductions: r<name><axis>k<0|1>, along one axis (from the end if negative), the axis kept as 1 with k1
static const NpuOperation npuReductions[] = {
    {"rsum", "ReduceSum", 2}, {"rmean", "ReduceMean", 2}, {"rmax", "ReduceMax", 2}, {"rmin", "ReduceMin", 2},
    {NULL, NULL, 0}};

static int npuFail(NpuProgram *program, const char *what)
{
    snprintf(program->error, sizeof(program->error), "%s", what);
    return 0;
}

static void npuShapeText(char *text, size_t size, const NpuNode *node)
{
    int at = snprintf(text, size, "[");
    for (int d = 0; d < node->rank && at < (int)size; d++)
        at += snprintf(text + at, size - at, d ? ", %lld" : "%lld", (long long)node->dims[d]);
    if (at < (int)size)
        snprintf(text + at, size - at, "]");
}

static int64_t npuElementsOf(const NpuNode *node)
{
    int64_t count = 1;
    for (int d = 0; d < node->rank; d++)
        count *= node->dims[d];
    return count;
}

// "a,b,c,...": count integers into values; 0 when the text is not that
static int npuIntegers(const char *text, int64_t *values, int count)
{
    for (int i = 0; i < count; i++)
    {
        char *end;
        values[i] = strtoll(text, &end, 10);
        if (end == text || (i < count - 1 && *end != ','))
            return 0;
        text = end + (i < count - 1 ? 1 : 0);
    }
    return *text == 0;
}

// an i64 constant of these values, its index
static int npuI64(NpuProgram *program, const int64_t *values, int count)
{
    NpuNode *constant = &program->nodes[program->count];
    constant->axisConstant = 1;
    constant->valueCount = count;
    memcpy(constant->values, values, sizeof(int64_t) * (size_t)count);
    constant->rank = 1;
    constant->dims[0] = count;
    return program->count++;
}

// count i64 numbers as npuNode's sequence says
static int npuSequence(NpuProgram *program, int sequence, int64_t a, int64_t b, int64_t count)
{
    NpuNode *constant = &program->nodes[program->count];
    constant->axisConstant = 1;
    constant->sequence = sequence;
    constant->values[0] = a;
    constant->values[1] = b;
    constant->valueCount = (int)count;
    constant->rank = 1;
    constant->dims[0] = count;
    return program->count++;
}

static int64_t npuSequenceValue(const NpuNode *node, int64_t i)
{
    if (node->sequence == 1)
        return node->values[0] + i * node->values[1];
    int64_t at = i - node->values[0], n = node->values[1];
    return at < 0 ? -at - 1 : at < n ? at : 2 * n - 1 - at;
}

// an operation of two operands and this shape, its index
static int npuBinary(NpuProgram *program, const char *type, int a, int b, int rank, const int64_t *dims)
{
    NpuNode *node = &program->nodes[program->count];
    node->type = type;
    node->arity = 2;
    node->operands[0] = a;
    node->operands[1] = b;
    node->rank = rank;
    memcpy(node->dims, dims, sizeof(int64_t) * (size_t)rank);
    return program->count++;
}

// an operation of these operands and this shape, its index
static int npuOperation(NpuProgram *program, const char *type, int arity, const int *operands, int rank,
                        const int64_t *dims)
{
    NpuNode *node = &program->nodes[program->count];
    node->type = type;
    node->arity = arity;
    for (int o = 0; o < arity; o++)
        node->operands[o] = operands[o];
    node->rank = rank;
    memcpy(node->dims, dims, sizeof(int64_t) * (size_t)rank);
    return program->count++;
}

// x's elements along the axis at the places of a sequence
static int npuTakeAlong(NpuProgram *program, int x, int axis, int sequence, int64_t count)
{
    int64_t dims[NPU_NODE_RANK], at = axis;
    int rank = program->nodes[x].rank;
    memcpy(dims, program->nodes[x].dims, sizeof(dims));
    dims[axis] = count;
    int operands[3] = {x, sequence, npuI64(program, &at, 1)};
    return npuOperation(program, "Gather", 3, operands, rank, dims);
}

// the input of a pooling without what its windows do not reach at the end, which the NPU's compiler (8.5) gets wrong
// or refuses: padsEnd the pads after it, less than those before it or 0, and the input cut where that is not enough
static int npuReached(NpuProgram *program, int x, int spatial, const int64_t *kernel, const int64_t *strides,
                      const int64_t *pads, int64_t *padsEnd)
{
    int rank = program->nodes[x].rank, cut = 0;
    int64_t begin[NPU_NODE_RANK] = {0}, end[NPU_NODE_RANK], steps[NPU_NODE_RANK];
    for (int d = 0; d < rank; d++)
    {
        end[d] = program->nodes[x].dims[d];
        steps[d] = 1;
    }
    for (int d = 0; d < spatial; d++)
    {
        int64_t rest = (end[2 + d] + 2 * pads[d] - kernel[d]) % strides[d];
        padsEnd[d] = pads[d] > rest ? pads[d] - rest : 0;
        if (rest > pads[d])
        {
            end[2 + d] -= rest - pads[d];
            cut = 1;
        }
    }
    if (!cut)
        return x;
    int operands[4] = {x, npuI64(program, begin, rank), npuI64(program, end, rank), npuI64(program, steps, rank)};
    return npuOperation(program, "StridedSlice", 4, operands, rank, end);
}

// an average pooling with pads as the input padded with 0s pooled without, divided by the same of 1s (the share of
// each window in the input): the NPU's compiler gets most with pads wrong or refuses them. `pool` is the pooling, of x
static int npuPaddedAverage(NpuProgram *program, int x, const NpuNode *pool)
{
    int rank = pool->rank;
    int64_t dims[NPU_NODE_RANK], begin[NPU_NODE_RANK] = {0}, end[NPU_NODE_RANK] = {0}, padded[NPU_NODE_RANK];
    memcpy(dims, program->nodes[x].dims, sizeof(dims));
    memcpy(padded, dims, sizeof(padded));
    for (int d = 0; d < pool->spatial; d++)
    {
        begin[2 + d] = pool->pads[d];
        end[2 + d] = pool->padsEnd[d];
        padded[2 + d] += pool->pads[d] + pool->padsEnd[d];
    }
    int zero = program->count++;
    int one = program->count++;
    program->nodes[one].constant = 1;
    int scaled = npuBinary(program, "Multiply", x, zero, rank, dims);
    int sources[2] = {x, npuBinary(program, "Add", scaled, one, rank, dims)};
    int sides[2];
    for (int side = 0; side < 2; side++)
    {
        int operands[4] = {sources[side], npuI64(program, begin, rank), npuI64(program, end, rank), zero};
        int made = npuOperation(program, "Pad", 4, operands, rank, padded);
        program->nodes[made].padMode = 'c';
        NpuNode *average = &program->nodes[program->count];
        *average = *pool;
        memset(average->pads, 0, sizeof(average->pads));
        memset(average->padsEnd, 0, sizeof(average->padsEnd));
        average->operands[0] = made;
        sides[side] = program->count++;
    }
    return npuBinary(program, "Divide", sides[0], sides[1], rank, pool->dims);
}

// x [N, C, D, H, W] convolved in 3 dimensions as one 2-D convolution: the NPU's compiler unrolls a Convolution of 3
// dimensions into 2-D ones itself only with constant filters, and ours are the program's inputs. The input padded
// along D, its kd slices along D (one a filter's depth, every stride) stacked [N, C, D', kd, H, W], then [N, D', C,
// kd, H, W] and [N x D', C x kd, H, W]: the depth a batch, the slices channels. The filters [O, C / G, kd, kh, kw]
// are then [O, C / G x kd, kh, kw] (or [G, O / G, C / G x kd, kh, kw]), C's index c x kd + i in both; the 2-D
// convolution's result [N x D', O, H', W'] is [N, D', O, H', W'] and [N, O, D', H', W']. The convolution node is
// `node`, already the 2-D one's (strides, pads, dilations of H and W, type, dims); the input and filters' nodes.
static int npuConvolution3d(NpuProgram *program, NpuNode *node, int input, int filters, int64_t groups,
                            const int64_t depth[3])
{
    const NpuNode *x = &program->nodes[input];
    const NpuNode *w = &program->nodes[filters];
    int64_t n = x->dims[0], c = x->dims[1], d = x->dims[2], h = x->dims[3], wd = x->dims[4];
    int64_t o = w->dims[0], kd = w->dims[2], kh = w->dims[3], kw = w->dims[4];
    int64_t stride = depth[0], pad = depth[1], dilation = depth[2];
    int64_t padded = d + 2 * pad;
    int64_t out = (padded - dilation * (kd - 1) - 1) / stride + 1;
    if (kd > NPU_MAX_CONCAT)
    {
        snprintf(program->error, sizeof(program->error), "npuConv3d's filters are 8 deep at most, not %lld",
                 (long long)kd);
        return -1;
    }
    if (program->count + 24 + 6 * (int)kd > NPU_MAX_NODES)
    {
        snprintf(program->error, sizeof(program->error), "the program has too many operations (1022 at most)");
        return -1;
    }

    // the 2-D convolution's own node is built last: its settings kept aside
    NpuNode convolution = *node;
    memset(node, 0, sizeof(*node));
    int at = input;
    if (pad > 0)
    {
        int64_t begin[5] = {0, 0, pad, 0, 0}, dims[5] = {n, c, padded, h, wd};
        int operands[4] = {at, npuI64(program, begin, 5), npuI64(program, begin, 5), 0};
        NpuNode *zero = &program->nodes[program->count];
        zero->rank = 0;
        zero->constant = 0;
        operands[3] = program->count++;
        at = npuOperation(program, "Pad", 4, operands, 5, dims);
        program->nodes[at].padMode = 'c';
    }

    int slices[NPU_MAX_CONCAT];
    for (int64_t i = 0; i < kd; i++)
    {
        int64_t one[6] = {n, c, out, 1, h, wd};
        if (stride > 1)
        {
            // (a slice with a step here: wrong, or refused)
            int slice = npuTakeAlong(program, at, 2, npuSequence(program, 1, i * dilation, stride, out), out);
            slices[i] = npuBinary(program, "Reshape", slice, npuI64(program, one, 6), 6, one);
            continue;
        }
        int64_t begin[5] = {0, 0, i * dilation, 0, 0};
        int64_t end[5] = {n, c, i * dilation + (out - 1) * stride + 1, h, wd};
        int64_t steps[5] = {1, 1, stride, 1, 1};
        int64_t dims[5] = {n, c, out, h, wd};
        int operands[4] = {at, npuI64(program, begin, 5), npuI64(program, end, 5), npuI64(program, steps, 5)};
        int slice = npuOperation(program, "StridedSlice", 4, operands, 5, dims);
        slices[i] = npuBinary(program, "Reshape", slice, npuI64(program, one, 6), 6, one);
    }
    int64_t stacked[6] = {n, c, out, kd, h, wd};
    int stack = slices[0];
    if (kd > 1)
    {
        stack = npuOperation(program, "Concat", (int)kd, slices, 6, stacked);
        program->nodes[stack].axis = 3;
    }
    int64_t order[6] = {0, 2, 1, 3, 4, 5}, moved[6] = {n, out, c, kd, h, wd};
    stack = npuBinary(program, "Transpose", stack, npuI64(program, order, 6), 6, moved);
    int64_t flat[4] = {n * out, c * kd, h, wd};
    stack = npuBinary(program, "Reshape", stack, npuI64(program, flat, 4), 4, flat);

    int64_t perChannel = w->dims[1] * kd;
    int weights;
    if (groups > 1)
    {
        int64_t grouped[5] = {groups, o / groups, perChannel, kh, kw};
        weights = npuBinary(program, "Reshape", filters, npuI64(program, grouped, 5), 5, grouped);
    }
    else
    {
        int64_t folded[4] = {o, perChannel, kh, kw};
        weights = npuBinary(program, "Reshape", filters, npuI64(program, folded, 4), 4, folded);
    }

    // the 2-D convolution: [N x D', O, H', W']
    NpuNode *made = &program->nodes[program->count];
    *made = convolution;
    made->spatial = 2;
    made->rank = 4;
    made->dims[0] = n * out;
    made->dims[1] = o;
    made->dims[2] = convolution.dims[3];
    made->dims[3] = convolution.dims[4];
    made->operands[0] = stack;
    made->operands[1] = weights;
    int result = program->count++;

    int64_t split[5] = {n, out, o, convolution.dims[3], convolution.dims[4]};
    result = npuBinary(program, "Reshape", result, npuI64(program, split, 5), 5, split);
    int64_t back[5] = {0, 2, 1, 3, 4}, final[5] = {n, o, out, convolution.dims[3], convolution.dims[4]};
    return npuBinary(program, "Transpose", result, npuI64(program, back, 5), 5, final);
}

// a MatMul of a and b: matrices (the last two dimensions), the ones before broadcast (a batch)
static int npuMatMulNode(NpuProgram *program, NpuNode *node, const NpuNode *a, const NpuNode *b, int transposeA,
                         int transposeB)
{
    char aShape[96], bShape[96];
    npuShapeText(aShape, sizeof(aShape), a);
    npuShapeText(bShape, sizeof(bShape), b);
    node->type = "MatMul";
    node->arity = 2;
    node->transposeA = transposeA;
    node->transposeB = transposeB;
    if (a->rank < 2 || b->rank < 2)
    {
        snprintf(program->error, sizeof(program->error),
                 "npuMatMul takes two matrices (2 dimensions each, or more: a batch of them), not %s and %s", aShape,
                 bShape);
        return 0;
    }
    int ar = a->rank, br = b->rank;
    int64_t m = transposeA ? a->dims[ar - 1] : a->dims[ar - 2], k = transposeA ? a->dims[ar - 2] : a->dims[ar - 1];
    int64_t k2 = transposeB ? b->dims[br - 1] : b->dims[br - 2], n = transposeB ? b->dims[br - 2] : b->dims[br - 1];
    if (k != k2)
    {
        snprintf(program->error, sizeof(program->error),
                 "npuMatMul of %s and %s: the inner sizes differ (%lld and %lld)", aShape, bShape, (long long)k,
                 (long long)k2);
        return 0;
    }
    node->rank = ar > br ? ar : br;
    for (int d = 0; d < node->rank - 2; d++)
    {
        int ad = ar - node->rank + d, bd = br - node->rank + d;
        int64_t as = ad >= 0 ? a->dims[ad] : 1, bs = bd >= 0 ? b->dims[bd] : 1;
        if (as != bs && as != 1 && bs != 1)
        {
            snprintf(program->error, sizeof(program->error),
                     "npuMatMul of %s and %s: the batch sizes do not broadcast", aShape, bShape);
            return 0;
        }
        node->dims[d] = as == 1 ? bs : as;
    }
    node->dims[node->rank - 2] = m;
    node->dims[node->rank - 1] = n;
    return 1;
}

// a product's operand with its batch sizes repeated to these, when only some of them are stretched: the NPU's compiler
// refuses [4, 4, m, k] by [1, 4, k, n], and takes [4, 4, k, n] or [1, 1, k, n]
static int npuWholeBatch(NpuProgram *program, int operand, int rank, const int64_t *batch)
{
    const NpuNode *x = &program->nodes[operand];
    int64_t sizes[NPU_NODE_RANK], repeats[NPU_NODE_RANK], whole[NPU_NODE_RANK];
    int same = 1, stretched = 0;
    for (int d = 0; d < rank; d++)
    {
        int xd = x->rank - rank + d;
        sizes[d] = xd >= 0 ? x->dims[xd] : 1;
        whole[d] = d < rank - 2 ? batch[d] : sizes[d];
        repeats[d] = whole[d] / sizes[d];
        stretched |= repeats[d] > 1;
        same &= d >= rank - 2 || sizes[d] == 1;
    }
    if (!stretched || same)
        return operand;
    if (x->rank != rank)
        operand = npuBinary(program, "Reshape", operand, npuI64(program, sizes, rank), rank, sizes);
    return npuBinary(program, "Tile", operand, npuI64(program, repeats, rank), rank, whole);
}

// the program's nodes and their shapes, from its text and the inputs' shapes
// numpy's broadcast of two shapes into node's: dimensions from the last, each the same or 1; 0 when they do not
static int npuBroadcast(NpuProgram *program, NpuNode *node, const NpuNode *x, const NpuNode *y, const char *token)
{
    int rank = x->rank > y->rank ? x->rank : y->rank;
    int64_t dims[NPU_NODE_RANK];
    for (int d = 0; d < rank; d++)
    {
        int xd = x->rank - rank + d, yd = y->rank - rank + d;
        int64_t xs = xd >= 0 ? x->dims[xd] : 1, ys = yd >= 0 ? y->dims[yd] : 1;
        if (xs != ys && xs != 1 && ys != 1)
        {
            char xShape[96], yShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            npuShapeText(yShape, sizeof(yShape), y);
            snprintf(program->error, sizeof(program->error), "'%s' of shapes %s and %s: they do not broadcast", token,
                     xShape, yShape);
            return 0;
        }
        dims[d] = xs == 1 ? ys : xs;
    }
    node->rank = rank;
    memcpy(node->dims, dims, sizeof(dims[0]) * (size_t)rank);
    return 1;
}

// a node as a number: a condition converted (1 or 0); its index, or -1 with no room
static int npuAsNumber(NpuProgram *program, int index)
{
    if (!program->nodes[index].boolean)
        return index;
    if (program->count + 1 > NPU_MAX_NODES)
        return -1;
    NpuNode *node = &program->nodes[program->count];
    node->type = "Convert";
    node->arity = 1;
    node->operands[0] = index;
    node->rank = program->nodes[index].rank;
    memcpy(node->dims, program->nodes[index].dims, sizeof(node->dims));
    return program->count++;
}

// a node as a condition: a number compared with 0 (true where it is not); its index, or -1 with no room
static int npuAsCondition(NpuProgram *program, int index)
{
    if (program->nodes[index].boolean)
        return index;
    if (program->count + 2 > NPU_MAX_NODES)
        return -1;
    NpuNode *zero = &program->nodes[program->count];
    zero->rank = 0;
    zero->constant = 0;
    int zeroIndex = program->count++;
    NpuNode *node = &program->nodes[program->count];
    node->type = "NotEqual";
    node->arity = 2;
    node->boolean = 1;
    node->operands[0] = index;
    node->operands[1] = zeroIndex;
    node->rank = program->nodes[index].rank;
    memcpy(node->dims, program->nodes[index].dims, sizeof(node->dims));
    return program->count++;
}

// whether the NPU's compiler (8.5) loses a relu of this: it did of a sum with one array stretched, q [16, 16] + r
// [16, 1], whose negative elements stayed, and not of a difference, a product or other bounds
static int npuDropsRelu(const NpuProgram *program, int node)
{
    const NpuNode *sum = &program->nodes[node];
    while (sum->type && (strcmp(sum->type, "Reshape") == 0 || strcmp(sum->type, "Transpose") == 0 ||
                         strcmp(sum->type, "StridedSlice") == 0))
        sum = &program->nodes[sum->operands[0]];
    if (!sum->type || strcmp(sum->type, "Add") != 0)
        return 0;
    for (int o = 0; o < 2; o++)
    {
        const NpuNode *operand = &program->nodes[sum->operands[o]];
        if (operand->rank && npuElementsOf(operand) != npuElementsOf(sum))
            return 1;
    }
    return 0;
}

static int npuParseProgram(NpuProgram *program, const char *text, int inputCount, const int *ranks,
                           const int64_t (*dims)[NPU_MAX_RANK])
{
    int stack[NPU_MAX_NODES];
    int depth = 0;
    int named[NPU_MAX_NODES]; // s<k>'s
    int namedCount = 0;
    memset(program, 0, sizeof(*program));
    program->inputs = inputCount;

    // the inputs first, all of them (the graph's Parameters, in order), whether used or not
    for (int i = 0; i < inputCount; i++)
    {
        NpuNode *node = &program->nodes[program->count++];
        node->input = i;
        node->rank = ranks[i];
        memcpy(node->dims, dims[i], sizeof(dims[i]));
    }

    const char *at = text;
    while (*at)
    {
        while (*at == ' ')
            at++;
        if (!*at)
            break;
        char token[64];
        int length = 0;
        while (at[length] && at[length] != ' ' && length < 63)
        {
            token[length] = at[length];
            length++;
        }
        token[length] = 0;
        at += length;

        // p<digits> an input, c<number> a constant (not pow, ceil, conv: operations)
        if (token[0] == 'p' && token[1] >= '0' && token[1] <= '9')
        {
            int index = atoi(token + 1);
            if (index < 0 || index >= inputCount)
                return npuFail(program, "the program reads an input it was not given");
            if (depth >= NPU_MAX_NODES)
                return npuFail(program, "the program is too deep");
            stack[depth++] = index;
            continue;
        }

        // num: the one before as a number
        if (strcmp(token, "num") == 0)
        {
            if (depth < 1)
                return npuFail(program, "the program makes a number of a value it has not made");
            int number = npuAsNumber(program, stack[depth - 1]);
            if (number < 0)
                return npuFail(program, "the program has too many operations (1022 at most)");
            stack[depth - 1] = number;
            continue;
        }

        // x: the one before dropped
        if (token[0] == 'x' && token[1] == 0)
        {
            if (depth < 1)
                return npuFail(program, "the program drops a value it has not made");
            depth--;
            continue;
        }

        // s<k>: the one before named k; g<k>: it again
        if ((token[0] == 's' || token[0] == 'g') && token[1] >= '0' && token[1] <= '9')
        {
            int k = atoi(token + 1);
            if (k < 0 || k >= NPU_MAX_NODES)
                return npuFail(program, "the program names too many values");
            if (token[0] == 's')
            {
                if (depth < 1)
                    return npuFail(program, "the program names a value it has not made");
                while (namedCount <= k)
                    named[namedCount++] = -1;
                named[k] = stack[depth - 1];
                continue;
            }
            if (k >= namedCount || named[k] < 0)
                return npuFail(program, "the program uses a value it has not named");
            if (depth >= NPU_MAX_NODES)
                return npuFail(program, "the program is too deep");
            stack[depth++] = named[k];
            continue;
        }

        // room for an operation and the constant it may need
        if (program->count + 2 > NPU_MAX_NODES || depth >= NPU_MAX_NODES)
            return npuFail(program, "the program has too many operations (1022 at most)");
        NpuNode *node = &program->nodes[program->count];
        if (token[0] == 'c' && ((token[1] >= '0' && token[1] <= '9') || token[1] == '-' || token[1] == '.'))
        {
            node->constant = (float)atof(token + 1);
            node->rank = 0;
            stack[depth++] = program->count++;
            continue;
        }

        if (token[0] == 'm' && token[1] == 'm')
        {
            if (depth < 2)
                return npuFail(program, "a matrix product without two operands");
            const NpuNode *a = &program->nodes[stack[depth - 2]];
            const NpuNode *b = &program->nodes[stack[depth - 1]];
            if (!npuMatMulNode(program, node, a, b, token[2] == '1', token[2] && token[3] == '1'))
                return 0;
            if (program->count + 8 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            NpuNode product = *node;
            memset(node, 0, sizeof(*node));
            for (int o = 0; o < 2; o++)
                product.operands[o] = npuWholeBatch(program, stack[depth - 2 + o], product.rank, product.dims);
            program->nodes[program->count] = product;
            depth -= 2;
            stack[depth++] = program->count++;
            continue;
        }

        // conv<stride h>,<stride w>,<pad h>,<pad w>,<dilation h>,<dilation w>[,<groups>]: x [N, C, H, W], w [O, C / g,
        // kh, kw]; conv3d<strides d,h,w>,<pads d,h,w>,<dilations d,h,w>[,<groups>]: x [N, C, D, H, W], w [O, C / g,
        // kd, kh, kw]; conv1d<stride>,<pad>,<dilation>[,<groups>]: x [N, C, L], w [O, C / g, k]. groups 0: as many as
        // the input's channels, a depthwise convolution
        if (strncmp(token, "conv", 4) == 0)
        {
            int spatial = strncmp(token, "conv3d", 6) == 0 ? 3 : strncmp(token, "conv1d", 6) == 0 ? 1 : 2;
            const char *name = spatial == 3 ? "npuConv3d" : spatial == 1 ? "npuConv1d" : "npuConv2d";
            const char *list = token + (spatial == 2 ? 4 : 6);
            int64_t values[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            values[3 * spatial] = 1;
            if (!npuIntegers(list, values, 3 * spatial + 1) && !npuIntegers(list, values, 3 * spatial))
                return npuFail(program, "a convolution's attributes are not its strides, pads, dilations (and groups)");
            if (depth < 2)
                return npuFail(program, "a convolution without its input and filters");
            const NpuNode *x = &program->nodes[stack[depth - 2]];
            const NpuNode *w = &program->nodes[stack[depth - 1]];
            char xShape[96], wShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            npuShapeText(wShape, sizeof(wShape), w);
            if (x->rank != 2 + spatial || w->rank != 2 + spatial)
            {
                snprintf(program->error, sizeof(program->error), "%s takes an input %s and filters %s, not %s and %s",
                         name,
                         spatial == 3   ? "[N, C, D, H, W]"
                         : spatial == 1 ? "[N, C, L]"
                                        : "[N, C, H, W]",
                         spatial == 3   ? "[O, C, kd, kh, kw]"
                         : spatial == 1 ? "[O, C, k]"
                                        : "[O, C, kh, kw]",
                         xShape, wShape);
                return 0;
            }
            if (spatial == 1)
            {
                // a 2-D convolution of height 1: x [N, C, 1, L], w [O, C / g, 1, k], the result [N, O, 1, L'] then
                // [N, O, L']
                if (program->count + 8 > NPU_MAX_NODES)
                    return npuFail(program, "the program has too many operations (1022 at most)");
                int64_t tall[4] = {x->dims[0], x->dims[1], 1, x->dims[2]};
                int64_t filtersTall[4] = {w->dims[0], w->dims[1], 1, w->dims[2]};
                stack[depth - 2] = npuBinary(program, "Reshape", stack[depth - 2], npuI64(program, tall, 4), 4, tall);
                stack[depth - 1] =
                    npuBinary(program, "Reshape", stack[depth - 1], npuI64(program, filtersTall, 4), 4, filtersTall);
                int64_t two[7] = {1, values[0], 0, values[1], 1, values[2], values[3]};
                memcpy(values, two, sizeof(two));
                spatial = 2;
                node = &program->nodes[program->count];
                x = &program->nodes[stack[depth - 2]];
                w = &program->nodes[stack[depth - 1]];
            }
            int64_t groups = values[3 * spatial] ? values[3 * spatial] : x->dims[1];
            if (groups < 1 || x->dims[1] % groups != 0 || w->dims[0] % groups != 0)
            {
                snprintf(program->error, sizeof(program->error),
                         "%s of %s with filters %s in %lld groups: the input's channels and the filters' count are "
                         "each a multiple of the groups",
                         name, xShape, wShape, (long long)groups);
                return 0;
            }
            if (x->dims[1] / groups != w->dims[1])
            {
                snprintf(program->error, sizeof(program->error),
                         "%s of %s with filters %s%s: the filters' channels are %lld, the input's%s %lld", name, xShape,
                         wShape, groups > 1 ? " in groups" : "", (long long)w->dims[1], groups > 1 ? " a group's" : "",
                         (long long)(x->dims[1] / groups));
                return 0;
            }
            int filters = stack[depth - 1];
            if (groups > 1 && spatial == 2)
            {
                // GroupConvolution's filters: [G, O / G, C / G, kh, kw]
                if (program->count + 3 > NPU_MAX_NODES)
                    return npuFail(program, "the program has too many operations (1022 at most)");
                int64_t grouped[NPU_NODE_RANK] = {groups, w->dims[0] / groups, w->dims[1]};
                for (int d = 0; d < spatial; d++)
                    grouped[3 + d] = w->dims[2 + d];
                filters = npuBinary(program, "Reshape", filters, npuI64(program, grouped, 3 + spatial), 3 + spatial,
                                    grouped);
                node = &program->nodes[program->count];
                w = &program->nodes[stack[depth - 1]];
            }
            node->type = groups > 1 ? "GroupConvolution" : "Convolution";
            node->arity = 2;
            node->spatial = spatial;
            node->rank = 2 + spatial;
            node->dims[0] = x->dims[0];
            node->dims[1] = w->dims[0];
            for (int d = 0; d < spatial; d++)
            {
                node->strides[d] = values[d];
                node->pads[d] = values[spatial + d];
                node->dilations[d] = values[2 * spatial + d];
                int64_t extent = x->dims[2 + d] + 2 * node->pads[d] - node->dilations[d] * (w->dims[2 + d] - 1) - 1;
                if (node->strides[d] <= 0 || node->dilations[d] <= 0 || node->pads[d] < 0 || extent < 0)
                {
                    snprintf(program->error, sizeof(program->error),
                             "%s of %s with filters %s: the filters do not fit the input (strides and dilations at "
                             "least 1, pads at least 0)",
                             name, xShape, wShape);
                    return 0;
                }
                node->dims[2 + d] = extent / node->strides[d] + 1;
            }
            if (spatial == 3)
            {
                // as a 2-D convolution of H and W (npuConvolution3d), D's settings apart
                int64_t along[3] = {node->strides[0], node->pads[0], node->dilations[0]};
                for (int d = 0; d < 2; d++)
                {
                    node->strides[d] = node->strides[d + 1];
                    node->pads[d] = node->pads[d + 1];
                    node->dilations[d] = node->dilations[d + 1];
                }
                int made = npuConvolution3d(program, node, stack[depth - 2], filters, groups, along);
                if (made < 0)
                    return 0;
                depth -= 2;
                stack[depth++] = made;
                continue;
            }
            node->operands[0] = stack[depth - 2];
            node->operands[1] = filters;
            depth -= 2;
            stack[depth++] = program->count++;
            if (strncmp(token, "conv1d", 6) == 0)
            {
                // [N, O, 1, L'] -> [N, O, L']
                const NpuNode *made = &program->nodes[stack[depth - 1]];
                int64_t flat[3] = {made->dims[0], made->dims[1], made->dims[3]};
                stack[depth - 1] = npuBinary(program, "Reshape", stack[depth - 1], npuI64(program, flat, 3), 3, flat);
            }
            continue;
        }

        // mpool / apool<kernel h>,<kernel w>,<stride h>,<stride w>,<pad h>,<pad w>: x [N, C, H, W]; mpool3d / apool3d
        // <kernel d,h,w>,<strides d,h,w>,<pads d,h,w>: x [N, C, D, H, W]; mpool1d / apool1d<kernel>,<stride>,<pad>:
        // x [N, C, L]
        if (strncmp(token, "mpool", 5) == 0 || strncmp(token, "apool", 5) == 0)
        {
            int spatial = strncmp(token + 5, "3d", 2) == 0 ? 3 : strncmp(token + 5, "1d", 2) == 0 ? 1 : 2;
            int oneDimension = spatial == 1;
            int64_t values[9];
            if (!npuIntegers(token + (spatial == 2 ? 5 : 7), values, 3 * spatial))
                return npuFail(program, "a pooling's attributes are not its kernel, strides and pads");
            if (depth < 1)
                return npuFail(program, "a pooling without its input");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            const char *name = token[0] == 'm' ? (spatial == 3 ? "npuMaxPool3d" : spatial == 1 ? "npuMaxPool1d" : "npuMaxPool")
                                               : (spatial == 3 ? "npuAvgPool3d" : spatial == 1 ? "npuAvgPool1d" : "npuAvgPool");
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            if (x->rank != 2 + spatial)
            {
                snprintf(program->error, sizeof(program->error), "%s takes an input %s, not %s", name,
                         spatial == 3   ? "[N, C, D, H, W]"
                         : spatial == 1 ? "[N, C, L]"
                                        : "[N, C, H, W]",
                         xShape);
                return 0;
            }
            if (oneDimension)
            {
                // a 2-D pooling of height 1: x [N, C, 1, L], the result [N, C, 1, L'] then [N, C, L'] (of width 1 the
                // NPU's max pooling is wrong)
                if (program->count + 24 > NPU_MAX_NODES)
                    return npuFail(program, "the program has too many operations (1022 at most)");
                int64_t k = values[0], stride = values[1], pad = values[2];
                int64_t extent = x->dims[2] + 2 * pad - k;
                if (k <= 0 || stride <= 0 || pad < 0 || extent < 0)
                {
                    snprintf(program->error, sizeof(program->error),
                             "%s of %s with a kernel of %lld: the kernel does not fit the input", name, xShape,
                             (long long)k);
                    return 0;
                }
                int64_t n = x->dims[0], c = x->dims[1], out = extent / stride + 1, padsEnd;
                int reached = npuReached(program, stack[depth - 1], 1, &k, &stride, &pad, &padsEnd);
                if (out == 1)
                {
                    // one window, all of it: the NPU's compiler refuses some of these as a pooling
                    int64_t axis = 2, one[3] = {n, c, 1};
                    int whole = npuBinary(program, token[0] == 'm' ? "ReduceMax" : "ReduceMean", reached,
                                          npuI64(program, &axis, 1), 3, one);
                    program->nodes[whole].keepDims = 1;
                    stack[depth - 1] = whole;
                    continue;
                }
                if (token[0] == 'm' && pad > 0 && pad < k)
                {
                    // a maximum's pads: the compiler takes them as 0s at some sizes. A window that reaches one has the
                    // element at that edge too, so that repeated changes none
                    int64_t begin[3] = {0, 0, pad}, end[3] = {0, 0, padsEnd};
                    int64_t wide[3] = {n, c, program->nodes[reached].dims[2] + pad + padsEnd};
                    int operands[3] = {reached, npuI64(program, begin, 3), npuI64(program, end, 3)};
                    reached = npuOperation(program, "Pad", 3, operands, 3, wide);
                    program->nodes[reached].padMode = 'e';
                    pad = padsEnd = 0;
                }
                int64_t tall[4] = {n, c, 1, program->nodes[reached].dims[2]};
                int at = npuBinary(program, "Reshape", reached, npuI64(program, tall, 4), 4, tall);
                int64_t pooled[4] = {n, c, 1, out};
                NpuNode pool;
                memset(&pool, 0, sizeof(pool));
                pool.type = token[0] == 'm' ? "MaxPool" : "AvgPool";
                pool.arity = 1;
                pool.spatial = 2;
                pool.rank = 4;
                memcpy(pool.dims, pooled, sizeof(pooled));
                pool.kernel[0] = 1;
                pool.kernel[1] = k;
                pool.strides[0] = 1;
                pool.strides[1] = stride;
                pool.pads[1] = pad;
                pool.padsEnd[1] = padsEnd;
                pool.operands[0] = at;
                int result;
                if (token[0] == 'a' && pad > 0)
                    result = npuPaddedAverage(program, at, &pool);
                else
                {
                    program->nodes[program->count] = pool;
                    result = program->count++;
                }
                int64_t flat[3] = {n, c, out};
                stack[depth - 1] = npuBinary(program, "Reshape", result, npuI64(program, flat, 3), 3, flat);
                continue;
            }
            if (program->count + 24 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            NpuNode pool;
            memset(&pool, 0, sizeof(pool));
            pool.type = token[0] == 'm' ? "MaxPool" : "AvgPool";
            pool.arity = 1;
            pool.spatial = spatial;
            pool.rank = 2 + spatial;
            pool.dims[0] = x->dims[0];
            pool.dims[1] = x->dims[1];
            for (int d = 0; d < spatial; d++)
            {
                pool.kernel[d] = values[d];
                pool.strides[d] = values[spatial + d];
                pool.pads[d] = values[2 * spatial + d];
                int64_t extent = x->dims[2 + d] + 2 * pool.pads[d] - pool.kernel[d];
                if (pool.kernel[d] <= 0 || pool.strides[d] <= 0 || pool.pads[d] < 0 || extent < 0)
                {
                    char kernel[64] = "";
                    for (int k = 0; k < spatial; k++)
                        snprintf(kernel + strlen(kernel), sizeof(kernel) - strlen(kernel), "%s%lld", k ? " x " : "",
                                 (long long)values[k]);
                    snprintf(program->error, sizeof(program->error),
                             "%s of %s with a kernel of %s: the kernel does not fit the input", name, xShape, kernel);
                    return 0;
                }
                pool.dims[2 + d] = extent / pool.strides[d] + 1;
            }
            int at = npuReached(program, stack[depth - 1], spatial, pool.kernel, pool.strides, pool.pads, pool.padsEnd);
            pool.operands[0] = at;
            int pads = 0, same = 1;
            for (int d = 0; d < spatial; d++)
            {
                pads |= pool.pads[d] > 0;
                same &= pool.pads[d] == pool.pads[0] && pool.padsEnd[d] == pool.pads[0];
            }
            if (token[0] == 'a' && pads && !same)
            {
                stack[depth - 1] = npuPaddedAverage(program, at, &pool);
                continue;
            }
            program->nodes[program->count] = pool;
            stack[depth - 1] = program->count++;
            continue;
        }

        // reshape<sizes> / transpose<order>: the one before, and an i64 constant of the sizes or the order
        if (strncmp(token, "reshape", 7) == 0 || strncmp(token, "transpose", 9) == 0)
        {
            int reshape = token[0] == 'r';
            const char *list = token + (reshape ? 7 : 9);
            int64_t values[NPU_MAX_RANK];
            int count = 0;
            while (*list && count < NPU_MAX_RANK + 1)
            {
                char *end;
                int64_t value = strtoll(list, &end, 10);
                if (end == list || (*end && *end != ','))
                    return npuFail(program, "a reshape's sizes or a transpose's order are not integers");
                if (count < NPU_MAX_RANK)
                    values[count] = value;
                count++;
                list = *end ? end + 1 : end;
            }
            if (depth < 1)
                return npuFail(program, "a reshape or transpose without its operand");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            int64_t out[NPU_MAX_RANK];
            if (reshape)
            {
                if (count < 1 || count > NPU_MAX_RANK)
                    return npuFail(program, "npuReshape takes 1 to 5 sizes");
                int64_t known = 1, total = npuElementsOf(x);
                int unknown = -1;
                for (int d = 0; d < count; d++)
                {
                    if (values[d] == -1 && unknown < 0)
                        unknown = d;
                    else if (values[d] < 0)
                        return npuFail(program, "npuReshape's sizes are 0 or more, one of them -1 at most");
                    else
                        known *= values[d];
                    out[d] = values[d];
                }
                if (unknown >= 0)
                {
                    if (known == 0 || total % known != 0)
                    {
                        snprintf(program->error, sizeof(program->error),
                                 "npuReshape of %s: its %lld elements do not fill the sizes given", xShape,
                                 (long long)total);
                        return 0;
                    }
                    out[unknown] = total / known;
                    values[unknown] = out[unknown];
                }
                else if (known != total)
                {
                    snprintf(program->error, sizeof(program->error),
                             "npuReshape of %s: %lld elements, the sizes given hold %lld", xShape, (long long)total,
                             (long long)known);
                    return 0;
                }
            }
            else
            {
                if (count == 0)
                {
                    count = x->rank;
                    for (int d = 0; d < count; d++)
                        values[d] = count - 1 - d;
                }
                int seen[NPU_MAX_RANK] = {0, 0, 0, 0};
                if (count != x->rank)
                {
                    snprintf(program->error, sizeof(program->error),
                             "npuTranspose of %s: the order names %d axes, it has %d", xShape, count, x->rank);
                    return 0;
                }
                for (int d = 0; d < count; d++)
                {
                    if (values[d] < 0 || values[d] >= x->rank || seen[values[d]]++)
                    {
                        snprintf(program->error, sizeof(program->error),
                                 "npuTranspose of %s: the order is not each axis (0 to %d) once", xShape, x->rank - 1);
                        return 0;
                    }
                    out[d] = x->dims[values[d]];
                }
            }

            NpuNode *constant = node;
            constant->axisConstant = 1;
            constant->valueCount = count;
            memcpy(constant->values, values, sizeof(int64_t) * (size_t)count);
            constant->rank = 1;
            constant->dims[0] = count;
            int constantIndex = program->count++;

            node = &program->nodes[program->count];
            node->type = reshape ? "Reshape" : "Transpose";
            node->arity = 2;
            node->rank = count;
            memcpy(node->dims, out, sizeof(int64_t) * (size_t)count);
            node->operands[0] = stack[depth - 1];
            node->operands[1] = constantIndex;
            stack[depth - 1] = program->count++;
            continue;
        }

        // cat<axis>n<count>: the count before, joined along the axis
        if (strncmp(token, "cat", 3) == 0)
        {
            char *end;
            int64_t axis = strtoll(token + 3, &end, 10);
            if (end == token + 3 || *end != 'n')
                return npuFail(program, "a concatenation is not written as cat<axis>n<count>");
            char *countEnd;
            long count = strtol(end + 1, &countEnd, 10);
            if (countEnd == end + 1 || *countEnd || count < 1 || count > NPU_MAX_CONCAT)
                return npuFail(program, "npuConcat joins 1 to 8 arrays");
            if (depth < count)
                return npuFail(program, "a concatenation without its operands");
            const NpuNode *first = &program->nodes[stack[depth - count]];
            int64_t normal = axis < 0 ? axis + first->rank : axis;
            char firstShape[96];
            npuShapeText(firstShape, sizeof(firstShape), first);
            if (normal < 0 || normal >= first->rank)
            {
                snprintf(program->error, sizeof(program->error), "npuConcat along axis %lld of %s: it has %d",
                         (long long)axis, firstShape, first->rank);
                return 0;
            }
            node->type = "Concat";
            node->arity = (int)count;
            node->axis = normal;
            node->rank = first->rank;
            memcpy(node->dims, first->dims, sizeof(node->dims));
            node->dims[normal] = 0;
            for (int o = 0; o < count; o++)
            {
                const NpuNode *x = &program->nodes[stack[depth - count + o]];
                int same = x->rank == first->rank;
                for (int d = 0; same && d < x->rank; d++)
                    same = d == normal || x->dims[d] == first->dims[d];
                if (!same)
                {
                    char xShape[96];
                    npuShapeText(xShape, sizeof(xShape), x);
                    snprintf(program->error, sizeof(program->error),
                             "npuConcat along axis %lld of %s and %s: the other sizes differ", (long long)axis,
                             firstShape, xShape);
                    return 0;
                }
                node->dims[normal] += x->dims[normal];
                node->operands[o] = stack[depth - count + o];
            }
            depth -= (int)count;
            stack[depth++] = program->count++;
            continue;
        }

        // slice<axis>,<start>,<end>,<step>: StridedSlice with begin, end and strides of every axis
        if (strncmp(token, "slice", 5) == 0)
        {
            int64_t values[4];
            if (!npuIntegers(token + 5, values, 4))
                return npuFail(program, "a slice's attributes are not four integers");
            if (depth < 1)
                return npuFail(program, "a slice without its operand");
            if (program->count + 4 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            int64_t axis = values[0] < 0 ? values[0] + x->rank : values[0];
            if (axis < 0 || axis >= x->rank || values[3] < 1)
            {
                snprintf(program->error, sizeof(program->error),
                         "npuSlice of %s along axis %lld: it has %d axes (and the step is 1 or more)", xShape,
                         (long long)values[0], x->rank);
                return 0;
            }
            int64_t size = x->dims[axis], start = values[1], stop = values[2], step = values[3];
            start = start < 0 ? start + size : start;
            stop = stop < 0 ? stop + size : stop;
            start = start < 0 ? 0 : start > size ? size : start;
            stop = stop < 0 ? 0 : stop > size ? size : stop;
            int64_t taken = stop > start ? (stop - start + step - 1) / step : 0;
            if (taken == 0)
            {
                snprintf(program->error, sizeof(program->error),
                         "npuSlice of %s along axis %lld from %lld to %lld: no elements", xShape, (long long)values[0],
                         (long long)values[1], (long long)values[2]);
                return 0;
            }

            // begin, end and strides: [0, size, 1] on the other axes
            int constants[3];
            for (int c = 0; c < 3; c++)
            {
                NpuNode *constant = &program->nodes[program->count];
                constant->axisConstant = 1;
                constant->valueCount = x->rank;
                constant->rank = 1;
                constant->dims[0] = x->rank;
                for (int d = 0; d < x->rank; d++)
                    constant->values[d] = c == 0 ? (d == axis ? start : 0)
                                          : c == 1 ? (d == axis ? stop : x->dims[d])
                                                   : (d == axis ? step : 1);
                constants[c] = program->count++;
            }

            node = &program->nodes[program->count];
            node->type = "StridedSlice";
            node->arity = 4;
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            node->dims[axis] = taken;
            node->operands[0] = stack[depth - 1];
            for (int c = 0; c < 3; c++)
                node->operands[1 + c] = constants[c];
            stack[depth - 1] = program->count++;
            continue;
        }

        // gather<axis>: x and the indices (f16 whole numbers, converted to i64), the axis an i64 constant
        if (strncmp(token, "gather", 6) == 0)
        {
            char *end;
            int64_t axis = strtoll(token + 6, &end, 10);
            if (end == token + 6 || *end)
                return npuFail(program, "a gather's axis is not an integer");
            if (depth < 2)
                return npuFail(program, "a gather without its array and indices");
            if (program->count + 4 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *x = &program->nodes[stack[depth - 2]];
            const NpuNode *indices = &program->nodes[stack[depth - 1]];
            char xShape[96], iShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            npuShapeText(iShape, sizeof(iShape), indices);
            int64_t normal = axis < 0 ? axis + x->rank : axis;
            if (normal < 0 || normal >= x->rank)
            {
                snprintf(program->error, sizeof(program->error), "npuGather along axis %lld of %s: it has %d",
                         (long long)axis, xShape, x->rank);
                return 0;
            }
            if (x->rank - 1 + indices->rank > NPU_MAX_RANK)
            {
                snprintf(program->error, sizeof(program->error),
                         "npuGather of %s by indices %s: the result has more than 5 dimensions", xShape, iShape);
                return 0;
            }

            NpuNode *convert = node;
            convert->type = "Convert";
            convert->arity = 1;
            convert->integer = 1;
            convert->rank = indices->rank;
            memcpy(convert->dims, indices->dims, sizeof(convert->dims));
            convert->operands[0] = stack[depth - 1];
            int convertIndex = program->count++;

            NpuNode *axes = &program->nodes[program->count];
            axes->axisConstant = 1;
            axes->valueCount = 1;
            axes->values[0] = normal;
            axes->rank = 1;
            axes->dims[0] = 1;
            int axesIndex = program->count++;

            node = &program->nodes[program->count];
            node->type = "Gather";
            node->arity = 3;
            node->rank = 0;
            for (int d = 0; d < x->rank; d++)
            {
                if (d != normal)
                    node->dims[node->rank++] = x->dims[d];
                else
                    for (int e = 0; e < indices->rank; e++)
                        node->dims[node->rank++] = indices->dims[e];
            }
            node->operands[0] = stack[depth - 2];
            node->operands[1] = convertIndex;
            node->operands[2] = axesIndex;
            depth -= 2;
            stack[depth++] = program->count++;
            continue;
        }

        // pad<mode><value>:<pads>: Pad with pads_begin and pads_end i64 constants (and the value an f16 one)
        if (token[0] == 'p' && token[1] == 'a' && token[2] == 'd')
        {
            char mode = token[3];
            char *end;
            double value = strtod(token + 4, &end);
            if ((mode != 'c' && mode != 'e' && mode != 'r' && mode != 's') || end == token + 4 || *end != ':')
                return npuFail(program, "a pad is not written as pad<c|e|r|s><value>:<pads>");
            int64_t pads[2 * NPU_MAX_RANK];
            int count = 0;
            const char *list = end + 1;
            while (*list)
            {
                char *next;
                int64_t pad = strtoll(list, &next, 10);
                if (next == list || (*next && *next != ',') || count >= 2 * NPU_MAX_RANK)
                    return npuFail(program, "a pad's sizes are not 1 or 2 per axis integers");
                pads[count++] = pad;
                list = *next ? next + 1 : next;
            }
            if (depth < 1)
                return npuFail(program, "a pad without its operand");
            if (program->count + 4 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            if (count == 1)
            {
                for (int d = 1; d < 2 * x->rank; d++)
                    pads[d] = pads[0];
                count = 2 * x->rank;
            }
            if (count != 2 * x->rank || x->rank == 0)
            {
                snprintf(program->error, sizeof(program->error),
                         "npuPad of %s: %d pairs of pads given, it has %d axes", xShape, count / 2, x->rank);
                return 0;
            }
            int64_t out[NPU_MAX_RANK];
            for (int d = 0; d < x->rank; d++)
            {
                int64_t before = pads[2 * d], after = pads[2 * d + 1];
                // reflect: less than the size (the edge not repeated); symmetric: at most the size
                int64_t limit = mode == 'r' ? x->dims[d] - 1 : mode == 's' ? x->dims[d] : INT64_MAX;
                if (before < 0 || after < 0 || before > limit || after > limit)
                {
                    snprintf(program->error, sizeof(program->error),
                             "npuPad of %s: the pads of axis %d (%lld, %lld) are 0 or more%s", xShape, d,
                             (long long)before, (long long)after,
                             mode == 'r'   ? ", and less than its size to reflect"
                             : mode == 's' ? ", and at most its size to mirror"
                                           : "");
                    return 0;
                }
                out[d] = x->dims[d] + before + after;
            }

            if (mode == 's')
            {
                // the compiler reads past the input for this mode: each axis's elements taken at their places
                if (program->count + 3 * x->rank + 1 > NPU_MAX_NODES)
                    return npuFail(program, "the program has too many operations (1022 at most)");
                int at = stack[depth - 1];
                for (int d = 0; d < x->rank; d++)
                    if (pads[2 * d] || pads[2 * d + 1])
                    {
                        int places = npuSequence(program, 2, pads[2 * d], x->dims[d], out[d]);
                        at = npuTakeAlong(program, at, d, places, out[d]);
                    }
                stack[depth - 1] = at;
                continue;
            }

            int operands[4];
            operands[0] = stack[depth - 1];
            for (int side = 0; side < 2; side++)
            {
                NpuNode *constant = &program->nodes[program->count];
                constant->axisConstant = 1;
                constant->valueCount = x->rank;
                constant->rank = 1;
                constant->dims[0] = x->rank;
                for (int d = 0; d < x->rank; d++)
                    constant->values[d] = pads[2 * d + side];
                operands[1 + side] = program->count++;
            }
            int arity = 3;
            if (mode == 'c')
            {
                NpuNode *fill = &program->nodes[program->count];
                fill->constant = (float)value;
                fill->rank = 0;
                operands[arity++] = program->count++;
            }

            node = &program->nodes[program->count];
            node->type = "Pad";
            node->arity = arity;
            node->padMode = mode;
            node->rank = x->rank;
            memcpy(node->dims, out, sizeof(out[0]) * (size_t)x->rank);
            for (int o = 0; o < arity; o++)
                node->operands[o] = operands[o];
            stack[depth - 1] = program->count++;
            continue;
        }

        // resize<mode><align>:<sizes> / x<scale>: Interpolate (opset11) with the sizes and axes i64 constants
        if (strncmp(token, "resize", 6) == 0)
        {
            char mode = token[6], align = token[6] ? token[7] : 0;
            const char *rest = align ? token + 8 : token + 7;
            if ((mode != 'n' && mode != 'l' && mode != 'c') || (align != '0' && align != '1') ||
                (*rest != ':' && *rest != 'x'))
                return npuFail(program, "a resize is not written as resize<n|l|c><0|1>:<sizes> or x<scale>");
            if (depth < 1)
                return npuFail(program, "a resize without its operand");
            if (program->count + 3 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            if (x->rank == 0)
                return npuFail(program, "npuResize of a number");
            int64_t sizes[NPU_MAX_RANK];
            int count = 0;
            if (*rest == 'x')
            {
                char *end;
                double scale = strtod(rest + 1, &end);
                if (end == rest + 1 || *end || !(scale > 0))
                    return npuFail(program, "a resize's scale is not a number more than 0");
                count = x->rank >= 2 ? 2 : 1;
                for (int d = 0; d < count; d++)
                    sizes[d] = (int64_t)(x->dims[x->rank - count + d] * scale);
            }
            else
            {
                const char *list = rest + 1;
                while (*list)
                {
                    char *next;
                    int64_t size = strtoll(list, &next, 10);
                    if (next == list || (*next && *next != ',') || count >= NPU_MAX_RANK)
                        return npuFail(program, "a resize's sizes are not 1 to 5 integers");
                    sizes[count++] = size;
                    list = *next ? next + 1 : next;
                }
                if (count > x->rank)
                {
                    snprintf(program->error, sizeof(program->error),
                             "npuResize of %s: %d sizes given, it has %d axes", xShape, count, x->rank);
                    return 0;
                }
            }
            for (int d = 0; d < count; d++)
                if (sizes[d] < 1)
                {
                    snprintf(program->error, sizeof(program->error),
                             "npuResize of %s: a size of %lld (sizes are 1 or more)", xShape, (long long)sizes[d]);
                    return 0;
                }

            // only the axes whose size changes
            int64_t resized[NPU_MAX_RANK], axes[NPU_MAX_RANK];
            int changed = 0;
            for (int d = 0; d < count; d++)
                if (sizes[d] != x->dims[x->rank - count + d])
                {
                    resized[changed] = sizes[d];
                    axes[changed++] = x->rank - count + d;
                }
            if (changed == 0)
                continue;

            // linear with a last axis that does not change (a height alone): wrong at every size, so the axes that
            // change are made the last ones for it
            int rank = x->rank, turned = mode == 'l' && axes[changed - 1] != rank - 1, at = stack[depth - 1];
            int64_t whole[NPU_MAX_RANK], order[NPU_MAX_RANK], back[NPU_MAX_RANK], moved[NPU_MAX_RANK];
            memcpy(whole, x->dims, sizeof(whole[0]) * (size_t)rank);
            for (int d = 0; d < changed; d++)
                whole[axes[d]] = resized[d];
            if (turned)
            {
                if (program->count + 8 > NPU_MAX_NODES)
                    return npuFail(program, "the program has too many operations (1022 at most)");
                int stay = 0;
                for (int d = 0, c = 0; d < rank; d++)
                    if (c < changed && axes[c] == d)
                        order[rank - changed + c++] = d;
                    else
                        order[stay++] = d;
                for (int d = 0; d < rank; d++)
                {
                    moved[d] = x->dims[order[d]];
                    back[order[d]] = d;
                }
                at = npuBinary(program, "Transpose", at, npuI64(program, order, rank), rank, moved);
                for (int d = 0; d < changed; d++)
                    axes[d] = rank - changed + d;
                x = &program->nodes[at];
            }

            int constants[2];
            for (int c = 0; c < 2; c++)
            {
                NpuNode *constant = &program->nodes[program->count];
                constant->axisConstant = 1;
                constant->valueCount = changed;
                constant->rank = 1;
                constant->dims[0] = changed;
                for (int d = 0; d < changed; d++)
                    constant->values[d] = c == 0 ? resized[d] : axes[d];
                constants[c] = program->count++;
            }

            node = &program->nodes[program->count];
            node->type = "Interpolate";
            node->arity = 3;
            node->resizeMode = mode;
            node->alignCorners = align == '1';
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            for (int d = 0; d < changed; d++)
                node->dims[axes[d]] = resized[d];
            node->operands[0] = at;
            node->operands[1] = constants[0];
            node->operands[2] = constants[1];
            at = program->count++;
            if (turned)
                at = npuBinary(program, "Transpose", at, npuI64(program, back, rank), rank, whole);
            stack[depth - 1] = at;
            continue;
        }

        // scatter<axis>: ScatterUpdate of x, the indices (converted to i64), the updates, and the axis constant
        if (strncmp(token, "scatter", 7) == 0)
        {
            char *end;
            int64_t axis = strtoll(token + 7, &end, 10);
            if (end == token + 7 || *end)
                return npuFail(program, "a scatter's axis is not an integer");
            if (depth < 3)
                return npuFail(program, "a scatter without its array, indices and updates");
            if (program->count + 3 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *x = &program->nodes[stack[depth - 3]];
            const NpuNode *indices = &program->nodes[stack[depth - 2]];
            const NpuNode *updates = &program->nodes[stack[depth - 1]];
            char xShape[96], iShape[96], uShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            npuShapeText(iShape, sizeof(iShape), indices);
            npuShapeText(uShape, sizeof(uShape), updates);
            int64_t normal = axis < 0 ? axis + x->rank : axis;
            if (normal < 0 || normal >= x->rank)
            {
                snprintf(program->error, sizeof(program->error), "npuScatter along axis %lld of %s: it has %d",
                         (long long)axis, xShape, x->rank);
                return 0;
            }
            // the updates' shape: x's, the axis's size replaced by the indices' sizes
            int64_t expected[2 * NPU_MAX_RANK];
            int rank = 0;
            for (int d = 0; d < x->rank; d++)
            {
                if (d != normal)
                    expected[rank++] = x->dims[d];
                else
                    for (int e = 0; e < indices->rank; e++)
                        expected[rank++] = indices->dims[e];
            }
            int same = rank == updates->rank;
            for (int d = 0; same && d < rank; d++)
                same = expected[d] == updates->dims[d];
            if (!same)
            {
                snprintf(program->error, sizeof(program->error),
                         "npuScatter into %s by indices %s along axis %lld: the updates are %s, not x's sizes with "
                         "the axis's replaced by the indices'",
                         xShape, iShape, (long long)axis, uShape);
                return 0;
            }

            NpuNode *convert = node;
            convert->type = "Convert";
            convert->arity = 1;
            convert->integer = 1;
            convert->rank = indices->rank;
            memcpy(convert->dims, indices->dims, sizeof(convert->dims));
            convert->operands[0] = stack[depth - 2];
            int convertIndex = program->count++;

            NpuNode *axes = &program->nodes[program->count];
            axes->axisConstant = 1;
            axes->valueCount = 1;
            axes->values[0] = normal;
            axes->rank = 1;
            axes->dims[0] = 1;
            int axesIndex = program->count++;

            node = &program->nodes[program->count];
            node->type = "ScatterUpdate";
            node->arity = 4;
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            node->operands[0] = stack[depth - 3];
            node->operands[1] = convertIndex;
            node->operands[2] = stack[depth - 1];
            node->operands[3] = axesIndex;
            depth -= 3;
            stack[depth++] = program->count++;
            continue;
        }

        // topk<k>,<axis>,<largest>,<indices>: TopK (k a scalar i64 constant), its values or its indices as f16
        if (strncmp(token, "topk", 4) == 0)
        {
            int64_t values[4];
            if (!npuIntegers(token + 4, values, 4))
                return npuFail(program, "a top-k's attributes are not four integers");
            if (depth < 1)
                return npuFail(program, "a top-k without its operand");
            if (program->count + 3 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            int64_t normal = values[1] < 0 ? values[1] + x->rank : values[1];
            if (normal < 0 || normal >= x->rank)
            {
                snprintf(program->error, sizeof(program->error), "npuTopK along axis %lld of %s: it has %d",
                         (long long)values[1], xShape, x->rank);
                return 0;
            }
            if (values[0] < 1 || values[0] > x->dims[normal])
            {
                snprintf(program->error, sizeof(program->error),
                         "npuTopK of %s along axis %lld: k is %lld, 1 to the axis's size (%lld)", xShape,
                         (long long)values[1], (long long)values[0], (long long)x->dims[normal]);
                return 0;
            }

            NpuNode *k = node;
            k->axisConstant = 1;
            k->valueCount = 1;
            k->values[0] = values[0];
            k->rank = 0;
            int kIndex = program->count++;

            node = &program->nodes[program->count];
            node->type = "TopK";
            node->arity = 2;
            node->axis = normal;
            node->largest = values[2] != 0;
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            node->dims[normal] = values[0];
            node->operands[0] = stack[depth - 1];
            node->operands[1] = kIndex;
            int topk = program->count++;
            if (values[3])
            {
                const NpuNode *top = &program->nodes[topk];
                node = &program->nodes[program->count];
                node->type = "Convert";
                node->arity = 1;
                node->secondOutput = 1;
                node->rank = top->rank;
                memcpy(node->dims, top->dims, sizeof(node->dims));
                node->operands[0] = topk;
                topk = program->count++;
            }
            stack[depth - 1] = topk;
            continue;
        }

        // mvn<epsilon>: MVN (opset6) along the last axis, the axis an i64 constant
        if (strncmp(token, "mvn", 3) == 0)
        {
            char *end;
            double epsilon = strtod(token + 3, &end);
            if (end == token + 3 || *end || epsilon < 0)
                return npuFail(program, "a layer normalization's epsilon is not a number of 0 or more");
            if (depth < 1)
                return npuFail(program, "a layer normalization without its operand");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            if (x->rank < 1)
                return npuFail(program, "npuLayerNorm of a number");
            NpuNode *axes = node;
            axes->axisConstant = 1;
            axes->valueCount = 1;
            axes->values[0] = x->rank - 1;
            axes->rank = 1;
            axes->dims[0] = 1;
            int axesIndex = program->count++;

            node = &program->nodes[program->count];
            node->type = "MVN";
            node->arity = 2;
            node->epsilon = (float)epsilon;
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            node->operands[0] = stack[depth - 1];
            node->operands[1] = axesIndex;
            stack[depth - 1] = program->count++;
            continue;
        }

        // attn<causal>,<scale>: MatMul(q, k^T), times the scale, plus the mask, Softmax, MatMul by v
        if (strncmp(token, "attn", 4) == 0)
        {
            char *end;
            long causal = strtol(token + 4, &end, 10);
            double scale = *end == ',' ? strtod(end + 1, &end) : -1;
            if ((causal != 0 && causal != 1) || *end || scale < 0)
                return npuFail(program, "an attention is not written as attn<0|1>,<scale>");
            if (depth < 3)
                return npuFail(program, "an attention without its queries, keys and values");
            if (program->count + 6 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *q = &program->nodes[stack[depth - 3]];
            const NpuNode *k = &program->nodes[stack[depth - 2]];
            const NpuNode *v = &program->nodes[stack[depth - 1]];
            if (q->rank < 2)
                return npuFail(program, "npuAttention's queries are [..., L, d]: 2 dimensions or more");

            // scores = q k^T [..., L, S]
            int scores = program->count;
            if (!npuMatMulNode(program, node, q, k, 0, 1))
                return 0;
            node->operands[0] = stack[depth - 3];
            node->operands[1] = stack[depth - 2];
            program->count++;
            const NpuNode *scored = &program->nodes[scores];

            // * scale
            NpuNode *factor = &program->nodes[program->count];
            factor->constant = (float)(scale > 0 ? scale : 1.0 / sqrt((double)q->dims[q->rank - 1]));
            factor->rank = 0;
            int factorIndex = program->count++;
            NpuNode *scaled = &program->nodes[program->count];
            scaled->type = "Multiply";
            scaled->arity = 2;
            scaled->rank = scored->rank;
            memcpy(scaled->dims, scored->dims, sizeof(scaled->dims));
            scaled->operands[0] = scores;
            scaled->operands[1] = factorIndex;
            int last = program->count++;

            if (causal)
            {
                NpuNode *mask = &program->nodes[program->count];
                mask->causalMask = 1;
                mask->rank = 2;
                mask->dims[0] = scored->dims[scored->rank - 2];
                mask->dims[1] = scored->dims[scored->rank - 1];
                int maskIndex = program->count++;
                NpuNode *masked = &program->nodes[program->count];
                masked->type = "Add";
                masked->arity = 2;
                masked->rank = scored->rank;
                memcpy(masked->dims, scored->dims, sizeof(masked->dims));
                masked->operands[0] = last;
                masked->operands[1] = maskIndex;
                last = program->count++;
            }

            NpuNode *softmax = &program->nodes[program->count];
            softmax->type = "Softmax";
            softmax->arity = 1;
            softmax->rank = scored->rank;
            memcpy(softmax->dims, scored->dims, sizeof(softmax->dims));
            softmax->operands[0] = last;
            last = program->count++;

            node = &program->nodes[program->count];
            if (!npuMatMulNode(program, node, &program->nodes[last], v, 0, 0))
                return 0;
            node->operands[0] = last;
            node->operands[1] = stack[depth - 1];
            depth -= 3;
            stack[depth++] = program->count++;
            continue;
        }

        // gelu / gelutanh: Gelu (opset7)
        if (strcmp(token, "gelu") == 0 || strcmp(token, "gelutanh") == 0)
        {
            if (depth < 1)
                return npuFail(program, "a GELU without its operand");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            node->type = "Gelu";
            node->arity = 1;
            node->tanhApproximation = token[4] != 0;
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            node->operands[0] = stack[depth - 1];
            stack[depth - 1] = program->count++;
            continue;
        }

        // gn<groups>,<epsilon>,<affine>: Reshape x to [N, groups, -1], MVN along the last, Reshape back; then times
        // gamma and plus beta reshaped to [C, 1, ...]
        if (token[0] == 'g' && token[1] == 'n')
        {
            char *end;
            long groups = strtol(token + 2, &end, 10);
            double epsilon = *end == ',' ? strtod(end + 1, &end) : -1;
            long affine = *end == ',' ? strtol(end + 1, &end, 10) : -1;
            if (groups < 1 || epsilon < 0 || (affine != 0 && affine != 1) || *end)
                return npuFail(program, "a group normalization is not written as gn<groups>,<epsilon>,<0|1>");
            int operands = affine ? 3 : 1;
            if (depth < operands)
                return npuFail(program, "a group normalization without its operands");
            if (program->count + 14 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            int xIndex = stack[depth - operands];
            const NpuNode *x = &program->nodes[xIndex];
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            if (x->rank < 2 || x->dims[1] % groups != 0)
            {
                snprintf(program->error, sizeof(program->error),
                         "npuGroupNorm of %s in %ld groups: it takes [N, C, ...], C a multiple of the groups", xShape,
                         groups);
                return 0;
            }
            int64_t c = x->dims[1], images = x->dims[0] * c;
            int64_t rest = images ? npuElementsOf(x) / images : 0;
            for (int o = 1; o < operands; o++)
            {
                const NpuNode *p = &program->nodes[stack[depth - operands + o]];
                if (p->rank != 1 || p->dims[0] != c)
                {
                    char pShape[96];
                    npuShapeText(pShape, sizeof(pShape), p);
                    snprintf(program->error, sizeof(program->error),
                             "npuGroupNorm of %s: its %s is %s, not one per channel [%lld]", xShape,
                             o == 1 ? "gamma" : "beta", pShape, (long long)c);
                    return 0;
                }
            }
            int64_t grouped[3] = {x->dims[0], groups, c / groups * rest};
            int at = npuBinary(program, "Reshape", xIndex, npuI64(program, grouped, 3), 3, grouped);
            int64_t lastAxis = 2;
            at = npuBinary(program, "MVN", at, npuI64(program, &lastAxis, 1), 3, grouped);
            program->nodes[at].epsilon = (float)epsilon;
            at = npuBinary(program, "Reshape", at, npuI64(program, x->dims, x->rank), x->rank, x->dims);
            if (affine)
            {
                int64_t channel[NPU_MAX_RANK] = {c, 1, 1, 1, 1};
                for (int o = 1; o < 3; o++)
                {
                    int p = npuBinary(program, "Reshape", stack[depth - 3 + o], npuI64(program, channel, x->rank - 1),
                                      x->rank - 1, channel);
                    at = npuBinary(program, o == 1 ? "Multiply" : "Add", at, p, x->rank, x->dims);
                }
            }
            depth -= operands;
            stack[depth++] = at;
            continue;
        }

        // bn<epsilon>: x [N, C, ...], gamma, beta, mean, variance [C]
        if (token[0] == 'b' && token[1] == 'n')
        {
            char *end;
            double epsilon = strtod(token + 2, &end);
            if (end == token + 2 || *end || epsilon < 0)
                return npuFail(program, "a batch normalization's epsilon is not a number of 0 or more");
            if (depth < 5)
                return npuFail(program, "a batch normalization without its five operands");
            const NpuNode *x = &program->nodes[stack[depth - 5]];
            char xShape[96];
            npuShapeText(xShape, sizeof(xShape), x);
            if (x->rank < 2)
            {
                snprintf(program->error, sizeof(program->error),
                         "npuBatchNorm takes an input [N, C, ...] (2 to 5 dimensions), not %s", xShape);
                return 0;
            }
            static const char *names[] = {"gamma", "beta", "mean", "variance"};
            for (int o = 1; o < 5; o++)
            {
                const NpuNode *p = &program->nodes[stack[depth - 5 + o]];
                if (p->rank != 1 || p->dims[0] != x->dims[1])
                {
                    char pShape[96];
                    npuShapeText(pShape, sizeof(pShape), p);
                    snprintf(program->error, sizeof(program->error),
                             "npuBatchNorm of %s: its %s is %s, not one per channel [%lld]", xShape, names[o - 1],
                             pShape, (long long)x->dims[1]);
                    return 0;
                }
            }
            node->type = "BatchNormInference";
            node->arity = 5;
            node->epsilon = (float)epsilon;
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            for (int o = 0; o < 5; o++)
                node->operands[o] = stack[depth - 5 + o];
            depth -= 5;
            stack[depth++] = program->count++;
            continue;
        }

        // gmax / gavg: the max or the mean of x [N, C, ...] over every axis after N and C, kept as 1s ([N, C, 1, 1])
        if (strcmp(token, "gmax") == 0 || strcmp(token, "gavg") == 0)
        {
            if (depth < 1)
                return npuFail(program, "a global pooling without its input");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            if (x->rank < 3)
            {
                char xShape[96];
                npuShapeText(xShape, sizeof(xShape), x);
                snprintf(program->error, sizeof(program->error),
                         "%s takes an input [N, C, ...] of 3 to 5 dimensions, not %s",
                         token[1] == 'm' ? "npuGlobalMaxPool" : "npuGlobalAvgPool", xShape);
                return 0;
            }
            int64_t axes[NPU_MAX_RANK];
            int64_t dims[NPU_MAX_RANK];
            for (int d = 0; d < x->rank; d++)
            {
                if (d >= 2)
                    axes[d - 2] = d;
                dims[d] = d < 2 ? x->dims[d] : 1;
            }
            int input = stack[depth - 1];
            int rank = x->rank;
            int axesIndex = npuI64(program, axes, rank - 2);
            stack[depth - 1] = npuBinary(program, token[1] == 'm' ? "ReduceMax" : "ReduceMean", input, axesIndex, rank, dims);
            program->nodes[stack[depth - 1]].keepDims = 1;
            continue;
        }

        const NpuOperation *reduction = npuReductions;
        while (reduction->token && strncmp(token, reduction->token, strlen(reduction->token)) != 0)
            reduction++;
        if (reduction->token)
        {
            // r<name><axis>[,<axis>...]k<0|1>: the axes a constant of their own, the reduction's second operand
            const char *axisText = token + strlen(reduction->token);
            int64_t axes[NPU_MAX_RANK];
            int axisCount = 0;
            char *end = (char *)axisText;
            for (;;)
            {
                const char *from = end;
                int64_t axis = strtoll(from, &end, 10);
                if (end == from || axisCount == NPU_MAX_RANK)
                    return npuFail(program, "a reduction's axes are not written as <axis>[,<axis>...]k<0|1>");
                axes[axisCount++] = axis;
                if (*end != ',')
                    break;
                end++;
            }
            if (end[0] != 'k' || (end[1] != '0' && end[1] != '1') || end[2])
                return npuFail(program, "a reduction's axes are not written as <axis>[,<axis>...]k<0|1>");
            if (depth < 1)
                return npuFail(program, "a reduction without its operand");
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            int reduced[NPU_MAX_RANK] = {0};
            for (int a = 0; a < axisCount; a++)
            {
                int64_t normal = axes[a] < 0 ? axes[a] + x->rank : axes[a];
                if (normal < 0 || normal >= x->rank || reduced[normal])
                {
                    char xShape[96];
                    npuShapeText(xShape, sizeof(xShape), x);
                    snprintf(program->error, sizeof(program->error),
                             normal >= 0 && normal < x->rank
                                 ? "a reduction along axis %lld of %s twice"
                                 : "a reduction along axis %lld of %s: it has %d",
                             (long long)axes[a], xShape, x->rank);
                    return 0;
                }
                reduced[normal] = 1;
                axes[a] = normal;
            }

            NpuNode *axesNode = node;
            axesNode->axisConstant = 1;
            memcpy(axesNode->values, axes, sizeof(int64_t) * (size_t)axisCount);
            axesNode->valueCount = axisCount;
            axesNode->rank = 1;
            axesNode->dims[0] = axisCount;
            int axesIndex = program->count++;

            node = &program->nodes[program->count];
            node->type = reduction->type;
            node->arity = 2;
            node->axis = axes[0];
            node->keepDims = end[1] == '1';
            node->rank = 0;
            for (int d = 0; d < x->rank; d++)
            {
                if (!reduced[d])
                    node->dims[node->rank++] = x->dims[d];
                else if (node->keepDims)
                    node->dims[node->rank++] = 1;
            }
            node->operands[0] = stack[depth - 1];
            node->operands[1] = axesIndex;
            stack[depth - 1] = program->count++;
            continue;
        }

        // a condition: its operands made what it takes first (a comparison's numbers, a logical operation's
        // conditions, a select's condition then numbers), then the operation itself
        const NpuOperation *condition = npuConditions;
        while (condition->token && strcmp(condition->token, token) != 0)
            condition++;
        if (condition->token)
        {
            if (depth < condition->arity)
                return npuFail(program, "an operation without its operands");
            if (program->count + 2 * condition->arity + 1 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            int logical = strcmp(condition->token, "and") == 0 || strcmp(condition->token, "or") == 0 ||
                          strcmp(condition->token, "not") == 0;
            int select = strcmp(condition->token, "sel") == 0;
            int operands[3];
            for (int o = 0; o < condition->arity; o++)
            {
                int at = stack[depth - condition->arity + o];
                operands[o] = logical || (select && o == 0) ? npuAsCondition(program, at) : npuAsNumber(program, at);
            }
            NpuNode *made = &program->nodes[program->count];
            made->type = condition->type;
            made->arity = condition->arity;
            made->boolean = !select;
            memcpy(made->operands, operands, sizeof(int) * (size_t)condition->arity);
            const NpuNode *first = &program->nodes[operands[0]];
            if (condition->arity == 1)
            {
                made->rank = first->rank;
                memcpy(made->dims, first->dims, sizeof(made->dims));
            }
            else if (!npuBroadcast(program, made, first, &program->nodes[operands[1]], condition->token))
                return 0;
            if (select)
            {
                // the condition's shape, then's and else's broadcast together
                NpuNode shape = *made;
                if (!npuBroadcast(program, made, &shape, &program->nodes[operands[2]], condition->token))
                    return 0;
            }
            depth -= condition->arity;
            stack[depth++] = program->count++;
            continue;
        }

        const NpuOperation *operation = npuOperations;
        while (operation->token && strcmp(operation->token, token) != 0)
            operation++;
        if (!operation->token)
            return npuFail(program, "the program has an operation the runtime does not know");
        if (depth < operation->arity)
            return npuFail(program, "an operation without its operands");
        // a condition given to an operation on numbers is 1 or 0
        for (int o = 0; o < operation->arity; o++)
        {
            int number = npuAsNumber(program, stack[depth - operation->arity + o]);
            if (number < 0)
                return npuFail(program, "the program has too many operations (1022 at most)");
            stack[depth - operation->arity + o] = number;
        }
        if (program->count + 2 > NPU_MAX_NODES)
            return npuFail(program, "the program has too many operations (1022 at most)");
        node = &program->nodes[program->count];
        node->type = operation->type;
        node->arity = operation->arity;
        if (operation->arity == 1)
        {
            const NpuNode *x = &program->nodes[stack[depth - 1]];
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            node->operands[0] = stack[depth - 1];
            if (strcmp(node->type, "Softmax") == 0 && node->rank == 0)
                return npuFail(program, "npuSoftmax of a number: it needs an axis");
            depth -= 1;
            if (strcmp(node->type, "Relu") == 0 && npuDropsRelu(program, node->operands[0]))
            {
                if (program->count + 4 > NPU_MAX_NODES)
                    return npuFail(program, "the program has too many operations (1022 at most)");
                NpuNode relu = *node;
                memset(node, 0, sizeof(*node)); // the number 0
                int operands[3] = {0, relu.operands[0], program->count++};
                operands[0] = npuBinary(program, "Greater", operands[1], operands[2], relu.rank, relu.dims);
                program->nodes[operands[0]].boolean = 1;
                npuOperation(program, "Select", 3, operands, relu.rank, relu.dims);
                program->count--; // (counted below)
                program->keptRelus++;
            }
        }
        else
        {
            // numpy's broadcast: dimensions from the last, each the same or 1
            const NpuNode *x = &program->nodes[stack[depth - 2]];
            const NpuNode *y = &program->nodes[stack[depth - 1]];
            node->rank = x->rank > y->rank ? x->rank : y->rank;
            for (int d = 0; d < node->rank; d++)
            {
                int xd = x->rank - node->rank + d, yd = y->rank - node->rank + d;
                int64_t xs = xd >= 0 ? x->dims[xd] : 1, ys = yd >= 0 ? y->dims[yd] : 1;
                if (xs != ys && xs != 1 && ys != 1)
                {
                    char xShape[96], yShape[96];
                    npuShapeText(xShape, sizeof(xShape), x);
                    npuShapeText(yShape, sizeof(yShape), y);
                    snprintf(program->error, sizeof(program->error),
                             "'%s' of shapes %s and %s: they do not broadcast", operation->token, xShape, yShape);
                    return 0;
                }
                node->dims[d] = xs == 1 ? ys : xs;
            }
            node->operands[0] = stack[depth - 2];
            node->operands[1] = stack[depth - 1];
            depth -= 2;

            // max(x, 0) where it would be lost: x > 0 ? x : 0, which is not
            for (int o = 0; o < 2 && strcmp(node->type, "Maximum") == 0; o++)
            {
                int zero = node->operands[1 - o], of = node->operands[o];
                const NpuNode *bound = &program->nodes[zero];
                if (zero < program->inputs || bound->type || bound->rank || bound->axisConstant || bound->causalMask ||
                    bound->constant != 0 || !npuDropsRelu(program, of))
                    continue;
                node->type = "Greater";
                node->boolean = 1;
                node->operands[0] = of;
                node->operands[1] = zero;
                int operands[3] = {program->count++, of, zero};
                npuOperation(program, "Select", 3, operands, node->rank, node->dims);
                program->count--; // (counted below)
                program->keptRelus++;
                break;
            }
        }
        stack[depth++] = program->count++;
    }

    // the results: what the program left, one an expression (npuRun([r0, r1], (x) => [e0, e1], ...) leaves two)
    if (depth < 1 || depth > NPU_MAX_RESULTS)
        return npuFail(program, "the program does not leave 1 to 8 results");
    program->results = depth;
    for (int r = 0; r < depth; r++)
    {
        // a condition left as a result is 1 or 0
        if (program->nodes[stack[r]].boolean)
        {
            int number = npuAsNumber(program, stack[r]);
            if (number < 0)
                return npuFail(program, "the program has too many operations (1022 at most)");
            stack[r] = number;
        }

        // an input or a constant left alone, or an operation already a result, is copied through an operation of its
        // own: x + 0
        int copy = program->nodes[stack[r]].arity == 0;
        for (int e = 0; e < r; e++)
            copy |= stack[e] == stack[r];
        if (copy)
        {
            if (program->count + 2 > NPU_MAX_NODES)
                return npuFail(program, "the program has too many operations (1022 at most)");
            const NpuNode *x = &program->nodes[stack[r]];
            NpuNode *zero = &program->nodes[program->count];
            zero->rank = 0;
            zero->constant = 0;
            program->count++;
            NpuNode *node = &program->nodes[program->count];
            node->type = "Add";
            node->arity = 2;
            node->operands[0] = stack[r];
            node->operands[1] = program->count - 1;
            node->rank = x->rank;
            memcpy(node->dims, x->dims, sizeof(node->dims));
            stack[r] = program->count++;
        }
        program->resultNodes[r] = stack[r];
    }
    return 1;
}

static int64_t npuElements(const NpuNode *node)
{
    int64_t count = 1;
    for (int d = 0; d < node->rank; d++)
        count *= node->dims[d];
    return count;
}

typedef struct
{
    char *text;
    size_t length, capacity;
} NpuText;

static void npuAppend(NpuText *text, const char *format, ...)
{
    va_list arguments;
    for (;;)
    {
        size_t room = text->capacity - text->length;
        va_start(arguments, format);
        int length = vsnprintf(text->text ? text->text + text->length : NULL, room, format, arguments);
        va_end(arguments);
        if (length < 0)
            npuStop("writing the graph failed", 0);
        if ((size_t)length < room)
        {
            text->length += (size_t)length;
            return;
        }
        size_t capacity = text->capacity ? text->capacity * 2 : 4096;
        while (capacity - text->length <= (size_t)length)
            capacity *= 2;
        char *grown = realloc(text->text, capacity);
        if (!grown)
            npuStop("out of memory writing the graph", 0);
        text->text = grown;
        text->capacity = capacity;
    }
}

static void npuAppendPort(NpuText *xml, int id, const NpuNode *node, const char *names)
{
    npuAppend(xml, "<port id=\"%d\" precision=\"%s\"%s%s%s>", id,
              node->boolean ? "BOOL" : node->axisConstant || node->integer ? "I64" : "FP16",
              names ? " names=\"" : "", names ? names : "", names ? "\"" : "");
    for (int d = 0; d < node->rank; d++)
        npuAppend(xml, "<dim>%lld</dim>", (long long)node->dims[d]);
    npuAppend(xml, "</port>");
}

static uint16_t npuHalf(float value)
{
    // f16 of the constant, rounded to nearest, ties to even
    uint32_t bits;
    memcpy(&bits, &value, 4);
    uint32_t sign = (bits >> 16) & 0x8000, exponent = (bits >> 23) & 0xff, mantissa = bits & 0x7fffff;
    if (exponent == 0xff)
        return (uint16_t)(sign | 0x7c00 | (mantissa ? 0x200 : 0));
    if ((int)exponent - 127 + 15 >= 0x1f)
        return (uint16_t)(sign | 0x7c00);
    if ((int)exponent - 127 + 15 <= 0)
    {
        int shift = 14 - ((int)exponent - 127 + 15);
        uint32_t full = mantissa | 0x800000;
        return (uint16_t)(sign | (shift < 25 ? ((full >> shift) + ((full >> (shift - 1)) & 1)) : 0));
    }
    uint16_t half = (uint16_t)(sign | (((int)exponent - 127 + 15) << 10) | (mantissa >> 13));
    if ((mantissa & 0x1fff) > 0x1000 || ((mantissa & 0x1fff) == 0x1000 && (half & 1)))
        half++;
    return half;
}

// OpenVINO IR (version 11) of the program: its text, and the weights (the constants: f16 numbers, i64 axes)
static char *npuProgramXml(const NpuProgram *program, size_t *size, uint8_t **weights, size_t *weightsSize)
{
    NpuText xml = {NULL, 0, 0};
    // at most an f16 or 4 i64 (and alignment) per node
    size_t maskBytes = 0;
    for (int i = 0; i < program->count; i++)
        if (program->nodes[i].causalMask)
            maskBytes += (size_t)(program->nodes[i].dims[0] * program->nodes[i].dims[1]) * 2 + 8;
        else if (program->nodes[i].sequence)
            maskBytes += (size_t)program->nodes[i].dims[0] * 8 + 8;
    uint8_t *constants = calloc(NPU_MAX_NODES * (8 * NPU_NODE_RANK + 8) + maskBytes, 1);
    size_t constantBytes = 0;
    if (!constants)
        npuStop("out of memory writing the graph", 0);
    npuAppend(&xml, "<?xml version=\"1.0\"?>\n<net name=\"tslang_npu\" version=\"11\">\n<layers>\n");
    for (int i = 0; i < program->count; i++)
    {
        const NpuNode *node = &program->nodes[i];
        if (!node->type && i < program->inputs)
        {
            char name[16];
            snprintf(name, sizeof(name), "p%d", i);
            npuAppend(&xml, "<layer id=\"%d\" name=\"%s\" type=\"Parameter\" version=\"opset1\"><data shape=\"", i, name);
            for (int d = 0; d < node->rank; d++)
                npuAppend(&xml, d ? ",%lld" : "%lld", (long long)node->dims[d]);
            npuAppend(&xml, "\" element_type=\"f16\"/><output>");
            npuAppendPort(&xml, 0, node, name);
            npuAppend(&xml, "</output></layer>\n");
        }
        else if (!node->type && node->causalMask)
        {
            // f16 [L, S]: 0 at and below the diagonal, the lowest f16 above it (softmax gives it 0)
            constantBytes = (constantBytes + 7) & ~(size_t)7;
            uint16_t *mask = (uint16_t *)(constants + constantBytes);
            for (int64_t row = 0; row < node->dims[0]; row++)
                for (int64_t column = 0; column < node->dims[1]; column++)
                    mask[row * node->dims[1] + column] = column > row ? 0xfbff : 0;
            size_t bytes = (size_t)(node->dims[0] * node->dims[1]) * 2;
            npuAppend(&xml,
                      "<layer id=\"%d\" name=\"c%d\" type=\"Const\" version=\"opset1\"><data element_type=\"f16\" "
                      "shape=\"%lld,%lld\" offset=\"%zu\" size=\"%zu\"/><output>",
                      i, i, (long long)node->dims[0], (long long)node->dims[1], constantBytes, bytes);
            npuAppendPort(&xml, 0, node, NULL);
            npuAppend(&xml, "</output></layer>\n");
            constantBytes += bytes;
        }
        else if (!node->type && node->axisConstant)
        {
            // an i64 [count]: 8-byte aligned in the weights
            constantBytes = (constantBytes + 7) & ~(size_t)7;
            size_t bytes = (size_t)node->valueCount * 8;
            if (node->sequence)
                for (int64_t v = 0; v < node->valueCount; v++)
                    ((int64_t *)(constants + constantBytes))[v] = npuSequenceValue(node, v);
            else
                memcpy(constants + constantBytes, node->values, bytes);
            char shape[16] = ""; // a scalar's (TopK's k) empty
            if (node->rank)
                snprintf(shape, sizeof(shape), "%d", node->valueCount);
            npuAppend(&xml,
                      "<layer id=\"%d\" name=\"c%d\" type=\"Const\" version=\"opset1\"><data element_type=\"i64\" "
                      "shape=\"%s\" offset=\"%zu\" size=\"%zu\"/><output>",
                      i, i, shape, constantBytes, bytes);
            npuAppendPort(&xml, 0, node, NULL);
            npuAppend(&xml, "</output></layer>\n");
            constantBytes += bytes;
        }
        else if (!node->type)
        {
            uint16_t half = npuHalf(node->constant);
            memcpy(constants + constantBytes, &half, 2);
            npuAppend(&xml,
                      "<layer id=\"%d\" name=\"c%d\" type=\"Const\" version=\"opset1\"><data element_type=\"f16\" "
                      "shape=\"\" offset=\"%zu\" size=\"2\"/><output><port id=\"0\" precision=\"FP16\"/></output>"
                      "</layer>\n",
                      i, i, constantBytes);
            constantBytes += 2;
        }
        else
        {
            // BatchNormInference's opset5 form (x first; opset1's takes gamma first)
            npuAppend(&xml, "<layer id=\"%d\" name=\"n%d\" type=\"%s\" version=\"%s\">", i, i, node->type,
                      strcmp(node->type, "BatchNormInference") == 0 ? "opset5"
                      : strcmp(node->type, "Gather") == 0           ? "opset8"
                      : strcmp(node->type, "Interpolate") == 0      ? "opset11"
                      : strcmp(node->type, "MVN") == 0              ? "opset6"
                      : strcmp(node->type, "Gelu") == 0             ? "opset7"
                      : strcmp(node->type, "TopK") == 0 || strcmp(node->type, "ScatterUpdate") == 0 ? "opset3"
                                                                    : "opset1");
            if (strcmp(node->type, "MatMul") == 0)
                npuAppend(&xml, "<data transpose_a=\"%s\" transpose_b=\"%s\"/>", node->transposeA ? "true" : "false",
                          node->transposeB ? "true" : "false");
            else if (strcmp(node->type, "Softmax") == 0)
                npuAppend(&xml, "<data axis=\"%d\"/>", node->rank - 1);
            else if (strcmp(node->type, "Convolution") == 0 || strcmp(node->type, "GroupConvolution") == 0)
            {
                // each attribute a number an axis after N and C: "1,1" or "1,1,1"
                char strides[64] = "", pads[64] = "", dilations[64] = "";
                for (int d = 0; d < node->spatial; d++)
                {
                    const char *comma = d ? "," : "";
                    snprintf(strides + strlen(strides), sizeof(strides) - strlen(strides), "%s%lld", comma,
                             (long long)node->strides[d]);
                    snprintf(pads + strlen(pads), sizeof(pads) - strlen(pads), "%s%lld", comma,
                             (long long)node->pads[d]);
                    snprintf(dilations + strlen(dilations), sizeof(dilations) - strlen(dilations), "%s%lld", comma,
                             (long long)node->dilations[d]);
                }
                npuAppend(&xml,
                          "<data strides=\"%s\" dilations=\"%s\" pads_begin=\"%s\" pads_end=\"%s\" "
                          "auto_pad=\"explicit\"/>",
                          strides, dilations, pads, pads);
            }
            else if (strcmp(node->type, "MaxPool") == 0 || strcmp(node->type, "AvgPool") == 0)
            {
                // each attribute a number an axis after N and C
                char strides[64] = "", pads[64] = "", padsEnd[64] = "", kernel[64] = "";
                for (int d = 0; d < node->spatial; d++)
                {
                    const char *comma = d ? "," : "";
                    snprintf(strides + strlen(strides), sizeof(strides) - strlen(strides), "%s%lld", comma,
                             (long long)node->strides[d]);
                    snprintf(pads + strlen(pads), sizeof(pads) - strlen(pads), "%s%lld", comma,
                             (long long)node->pads[d]);
                    snprintf(padsEnd + strlen(padsEnd), sizeof(padsEnd) - strlen(padsEnd), "%s%lld", comma,
                             (long long)node->padsEnd[d]);
                    snprintf(kernel + strlen(kernel), sizeof(kernel) - strlen(kernel), "%s%lld", comma,
                             (long long)node->kernel[d]);
                }
                npuAppend(&xml,
                          "<data strides=\"%s\" pads_begin=\"%s\" pads_end=\"%s\" kernel=\"%s\" "
                          "rounding_type=\"floor\" auto_pad=\"explicit\"%s/>",
                          strides, pads, padsEnd, kernel, node->type[0] == 'A' ? " exclude-pad=\"true\"" : "");
            }
            else if (strcmp(node->type, "BatchNormInference") == 0)
                npuAppend(&xml, "<data epsilon=\"%.9g\"/>", (double)node->epsilon);
            else if (strcmp(node->type, "Tile") == 0)
                ;
            else if (strcmp(node->type, "Reshape") == 0)
                npuAppend(&xml, "<data special_zero=\"false\"/>");
            else if (strncmp(node->type, "Reduce", 6) == 0)
                npuAppend(&xml, "<data keep_dims=\"%s\"/>", node->keepDims ? "true" : "false");
            else if (strcmp(node->type, "Concat") == 0)
                npuAppend(&xml, "<data axis=\"%lld\"/>", (long long)node->axis);
            else if (strcmp(node->type, "StridedSlice") == 0)
            {
                // every axis's begin and end given (masks 0): the constants hold them all
                char masks[2 * NPU_MAX_RANK + 1] = "";
                for (int d = 0; d < node->rank; d++)
                    strcat(masks, d ? ",0" : "0");
                npuAppend(&xml, "<data begin_mask=\"%s\" end_mask=\"%s\" new_axis_mask=\"\" shrink_axis_mask=\"\" "
                                "ellipsis_mask=\"\"/>",
                          masks, masks);
            }
            else if (strcmp(node->type, "Convert") == 0)
                npuAppend(&xml, "<data destination_type=\"%s\"/>", node->integer ? "i64" : "f16");
            else if (strcmp(node->type, "Gather") == 0)
                npuAppend(&xml, "<data batch_dims=\"0\"/>");
            else if (strcmp(node->type, "Pad") == 0)
                npuAppend(&xml, "<data pad_mode=\"%s\"/>",
                          node->padMode == 'e'   ? "edge"
                          : node->padMode == 'r' ? "reflect"
                          : node->padMode == 's' ? "symmetric"
                                                 : "constant");
            else if (strcmp(node->type, "Interpolate") == 0)
                // nearest as PyTorch's (asymmetric, floor); linear and cubic half pixel as PyTorch's, or align corners
                npuAppend(&xml,
                          "<data mode=\"%s\" shape_calculation_mode=\"sizes\" coordinate_transformation_mode=\"%s\" "
                          "nearest_mode=\"floor\" antialias=\"false\" pads_begin=\"0\" pads_end=\"0\" "
                          "cube_coeff=\"-0.75\"/>",
                          node->resizeMode == 'n'   ? "nearest"
                          : node->resizeMode == 'c' ? "cubic"
                                                    : "linear_onnx",
                          node->resizeMode == 'n' ? "asymmetric"
                          : node->alignCorners    ? "align_corners"
                                                  : "pytorch_half_pixel");
            else if (strcmp(node->type, "MVN") == 0)
                npuAppend(&xml, "<data normalize_variance=\"true\" eps=\"%.9g\" eps_mode=\"inside_sqrt\"/>",
                          (double)node->epsilon);
            else if (strcmp(node->type, "Gelu") == 0)
                npuAppend(&xml, "<data approximation_mode=\"%s\"/>", node->tanhApproximation ? "TANH" : "ERF");
            else if (strcmp(node->type, "TopK") == 0)
                npuAppend(&xml, "<data axis=\"%lld\" mode=\"%s\" sort=\"value\" index_element_type=\"i32\"/>",
                          (long long)node->axis, node->largest ? "max" : "min");
            else if (strcmp(node->type, "Transpose") == 0 || strcmp(node->type, "ScatterUpdate") == 0)
                ;
            else if (node->arity == 2 || strcmp(node->type, "Select") == 0)
                npuAppend(&xml, "<data auto_broadcast=\"numpy\"/>");
            npuAppend(&xml, "<input>");
            for (int o = 0; o < node->arity; o++)
            {
                const NpuNode *operand = &program->nodes[node->operands[o]];
                if (node->secondOutput && o == 0)
                {
                    // TopK's indices: i32, its values' shape
                    npuAppend(&xml, "<port id=\"0\" precision=\"I32\">");
                    for (int d = 0; d < operand->rank; d++)
                        npuAppend(&xml, "<dim>%lld</dim>", (long long)operand->dims[d]);
                    npuAppend(&xml, "</port>");
                }
                else
                    npuAppendPort(&xml, o, operand, NULL);
            }
            npuAppend(&xml, "</input><output>");
            char names[16] = "";
            for (int r = 0; r < program->results; r++)
                if (program->resultNodes[r] == i)
                    snprintf(names, sizeof(names), r ? "result%d" : "result", r);
            npuAppendPort(&xml, node->arity, node, names[0] ? names : NULL);
            if (strcmp(node->type, "TopK") == 0)
            {
                npuAppend(&xml, "<port id=\"%d\" precision=\"I32\">", node->arity + 1);
                for (int d = 0; d < node->rank; d++)
                    npuAppend(&xml, "<dim>%lld</dim>", (long long)node->dims[d]);
                npuAppend(&xml, "</port>");
            }
            npuAppend(&xml, "</output></layer>\n");
        }
    }

    // the Result layers, after the operations, in the results' order
    for (int r = 0; r < program->results; r++)
    {
        npuAppend(&xml, "<layer id=\"%d\" name=\"result/sink_port_%d\" type=\"Result\" version=\"opset1\"><input>",
                  program->count + r, r);
        npuAppendPort(&xml, 0, &program->nodes[program->resultNodes[r]], NULL);
        npuAppend(&xml, "</input></layer>\n");
    }
    npuAppend(&xml, "</layers>\n<edges>\n");
    for (int i = 0; i < program->count; i++)
    {
        const NpuNode *node = &program->nodes[i];
        for (int o = 0; o < node->arity; o++)
        {
            const NpuNode *from = &program->nodes[node->operands[o]];
            // an operation's outputs numbered after its inputs; TopK's indices its second
            npuAppend(&xml, "<edge from-layer=\"%d\" from-port=\"%d\" to-layer=\"%d\" to-port=\"%d\"/>\n",
                      node->operands[o], from->type ? from->arity + (node->secondOutput && o == 0) : 0, i, o);
        }
    }
    for (int r = 0; r < program->results; r++)
        npuAppend(&xml, "<edge from-layer=\"%d\" from-port=\"%d\" to-layer=\"%d\" to-port=\"0\"/>\n",
                  program->resultNodes[r], program->nodes[program->resultNodes[r]].arity, program->count + r);
    npuAppend(&xml, "</edges>\n<rt_info><is_new_api value=\"true\"/><use_indices_for_io_metadata value=\"true\"/>"
                    "</rt_info>\n</net>\n");
    *size = xml.length;
    *weights = constants;
    *weightsSize = constantBytes;
    return xml.text;
}

// ---- graphs: one per program and input shapes, kept for the run

// a graph's execution with NpuArrays as its inputs (npuBoundList)
typedef struct
{
    void *arguments[NPU_MAX_INPUTS]; // each input's memory: an NpuArray's, or the graph's own buffer
    ze_handle list;
    uint64_t lastUse;
} NpuBoundList;

typedef struct
{
    char *key;             // the program and the input shapes
    NpuBoundList *bound;
    int boundCount, boundRoom;
    int inputs;
    size_t inputBytes[NPU_MAX_INPUTS];
    int results;
    size_t outputBytes[NPU_MAX_RESULTS];
    ze_handle graph, list; // list: the graph's execution, closed, run again for each call
    int sources[NPU_MAX_INPUTS];       // the call's input each of the graph's is made from (npuFoldInputs)
    int32_t *indices[NPU_MAX_INPUTS];  // which of its elements, NULL for all of them in order
    size_t sourceBytes[NPU_MAX_INPUTS]; // what is read of it
    uint8_t *input;        // what the graph was made from: a graph may keep reading it (an imported blob does)
    void *buffers[NPU_MAX_INPUTS + NPU_MAX_RESULTS]; // host memory the NPU reads (the inputs) and writes (the
                                                     // results, after them)
    uint64_t lastUse;
    // the call this graph computes whole, once one has been run by it (npuGraphOfCall): program NULL before
    char *program;
    int callInputs;
    int ranks[NPU_MAX_INPUTS];
    int64_t dims[NPU_MAX_INPUTS][NPU_MAX_RANK];
    int64_t elements[NPU_MAX_RESULTS]; // of each result
} NpuGraph;

#define NPU_GRAPHS 16
static NpuGraph npuGraphs[NPU_GRAPHS];
static uint64_t npuUses;

static void npuBuildLog(ze_handle graph)
{
    uint32_t size = 0;
    if (!graph || npu.graph->pfnBuildLogGetString(graph, &size, NULL) != 0 || size == 0)
        return;
    char *log = malloc(size + 1);
    if (log && npu.graph->pfnBuildLogGetString(graph, &size, log) == 0)
    {
        log[size] = 0;
        fprintf(stderr, "tslang npu: the NPU compiler says: %s\n", log);
    }
    free(log);
}

static uint64_t npuHash(const char *text)
{
    uint64_t hash = 14695981039346656037ull;
    for (; *text; text++)
        hash = (hash ^ (uint8_t)*text) * 1099511628211ull;
    return hash;
}

// what a program's graph is made as: one more each time that changes, so that none an earlier version kept is loaded
#define NPU_GRAPH_VERSION 2

// the disk cache: <dir>/graph<version>_<hash of the key>_c<compiler>_d<driver>.blob, the key, then the native blob;
// TSLANG_NPU_CACHE: a directory, or 0 for none; by default %LOCALAPPDATA%\tslang\npu-cache (Windows),
// $XDG_CACHE_HOME/tslang/npu-cache or ~/.cache/tslang/npu-cache
static int npuCachePath(char *path, size_t size, const char *key, int create)
{
    char dir[1024];
    const char *setting = getenv("TSLANG_NPU_CACHE");
    if (setting && strcmp(setting, "0") == 0)
        return 0;
    if (setting && *setting)
        snprintf(dir, sizeof(dir), "%s", setting);
    else
    {
#ifdef _WIN32
        const char *base = getenv("LOCALAPPDATA");
        if (!base || !*base)
            return 0;
        snprintf(dir, sizeof(dir), "%s\\tslang", base);
        if (create)
            CreateDirectoryA(dir, NULL);
        snprintf(dir, sizeof(dir), "%s\\tslang\\npu-cache", base);
#else
        const char *xdg = getenv("XDG_CACHE_HOME");
        const char *home = getenv("HOME");
        if (xdg && *xdg)
            snprintf(dir, sizeof(dir), "%s/tslang", xdg);
        else if (home && *home)
            snprintf(dir, sizeof(dir), "%s/.cache/tslang", home);
        else
            return 0;
        if (create)
        {
            char parent[1024];
            snprintf(parent, sizeof(parent), "%s", dir);
            char *slash = strrchr(parent, '/');
            if (slash)
            {
                *slash = 0;
                mkdir(parent, 0755);
            }
            mkdir(dir, 0755);
        }
        strncat(dir, "/npu-cache", sizeof(dir) - strlen(dir) - 1);
#endif
    }
#ifdef _WIN32
    if (create)
        CreateDirectoryA(dir, NULL);
    const char separator = '\\';
#else
    if (create)
        mkdir(dir, 0755);
    const char separator = '/';
#endif
    int length = snprintf(path, size, "%s%cgraph%d_%016llx_c%u.%u_d%u.blob", dir, separator,
                          NPU_GRAPH_VERSION, (unsigned long long)npuHash(key), npu.properties.compilerVersion.major,
                          npu.properties.compilerVersion.minor, npu.driverVersion);
    return length > 0 && (size_t)length < size;
}

static uint8_t *npuReadFile(const char *path, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        return NULL;
    uint8_t *data = NULL;
    if (fseek(file, 0, SEEK_END) == 0)
    {
        long length = ftell(file);
        if (length > 0 && fseek(file, 0, SEEK_SET) == 0 && (data = malloc((size_t)length)) &&
            fread(data, 1, (size_t)length, file) == (size_t)length)
            *size = (size_t)length;
        else
        {
            free(data);
            data = NULL;
        }
    }
    fclose(file);
    return data;
}

static void npuWriteCache(ze_handle graph, const char *key)
{
    char path[1200], temporary[1240];
    if (!npuCachePath(path, sizeof(path), key, 1))
        return;
    size_t size = 0;
    if (npu.graph->pfnGetNativeBinary(graph, &size, NULL) != 0 || size == 0)
        return;
    uint8_t *binary = malloc(size);
    if (binary && npu.graph->pfnGetNativeBinary(graph, &size, binary) == 0)
    {
        // written whole, then renamed: another run reading the cache sees all of it or none
        snprintf(temporary, sizeof(temporary), "%s.%u.tmp", path, (unsigned)(npuNow() * 1000.0));
        FILE *file = fopen(temporary, "wb");
        if (file)
        {
            uint32_t keyLength = (uint32_t)strlen(key);
            int written = fwrite(&keyLength, 4, 1, file) == 1 && fwrite(key, 1, keyLength, file) == keyLength &&
                          fwrite(binary, 1, size, file) == size;
            written &= fclose(file) == 0;
#ifdef _WIN32
            if (!written || !MoveFileExA(temporary, path, MOVEFILE_REPLACE_EXISTING))
#else
            if (!written || rename(temporary, path) != 0)
#endif
                remove(temporary);
            else if (npuVerbose())
                fprintf(stderr, "tslang npu: kept %s (%zu bytes)\n", path, size);
        }
    }
    free(binary);
}

// the graph, and in *input what it was made from, freed only with the graph: the driver may read it for the graph's
// life (a native blob's graph does: it lacks ZE_GRAPH_PROPERTIES_FLAG_NO_STANDARD_ALLOCATION, and freeing the blob
// made pfnGraphInitialize fail)
static ze_handle npuCreateGraph(const NpuProgram *program, const char *key, uint8_t **input)
{
    ze_handle graph = NULL;
    double start = npuNow();

    // compiled by an earlier run: the file starts with its key (another key of the same hash is compiled again)
    char path[1200];
    size_t fileSize = 0;
    uint8_t *file = npuCachePath(path, sizeof(path), key, 0) ? npuReadFile(path, &fileSize) : NULL;
    if (file)
    {
        uint32_t keyLength = 0;
        size_t keySize = strlen(key);
        if (fileSize > 4)
            memcpy(&keyLength, file, 4);
        if (fileSize > 4 + (size_t)keyLength && keyLength == keySize && memcmp(file + 4, key, keySize) == 0)
        {
            uint8_t *blob = file + 4 + keyLength;
            ze_graph_desc_2_t desc = {ZE_STRUCTURE_TYPE_GRAPH_DESC_2, NULL, ZE_GRAPH_FORMAT_NATIVE,
                                      fileSize - 4 - keyLength, blob, NULL, 0};
            if (npu.graph->pfnCreate2(npu.context, npu.device, &desc, &graph) == 0)
            {
                *input = file;
                if (npuVerbose())
                    fprintf(stderr, "tslang npu: %s loaded from %s in %.1f ms\n", key, path, npuNow() - start);
                return graph;
            }
            // a blob the driver no longer takes: compiled again, and written over
            graph = NULL;
        }
        free(file);
    }

    // serialized IR (the NPU plugin's VCLSerializerWithWeightsCopy): compiler version, 2 (xml and weights), the xml's
    // size and text, the weights' size and bytes
    size_t xmlSize = 0, weightsSize = 0;
    uint8_t *weights = NULL;
    char *xml = npuProgramXml(program, &xmlSize, &weights, &weightsSize);
    if (npuVerbose() > 1)
        fprintf(stderr, "%.*s", (int)xmlSize, xml);
    uint32_t count = 2;
    uint64_t xmlSize64 = xmlSize, weightsSize64 = weightsSize;
    size_t irSize = sizeof(npu.properties.compilerVersion) + sizeof(count) + 8 + xmlSize + 8 + weightsSize;
    uint8_t *ir = malloc(irSize), *p = ir;
    if (!ir)
        npuStop("out of memory for the graph", 0);
    memcpy(p, &npu.properties.compilerVersion, sizeof(npu.properties.compilerVersion));
    p += sizeof(npu.properties.compilerVersion);
    memcpy(p, &count, sizeof(count));
    p += sizeof(count);
    memcpy(p, &xmlSize64, 8);
    p += 8;
    memcpy(p, xml, xmlSize);
    p += xmlSize;
    memcpy(p, &weightsSize64, 8);
    p += 8;
    if (weightsSize)
        memcpy(p, weights, weightsSize);
    free(xml);
    free(weights);

    // inputs and output by index, f16, laid out by rank
    static const char *layouts[] = {"**SCALAR**", "C", "NC", "CHW", "NCHW", "NCDHW"};
    NpuText flags = {NULL, 0, 0};
    npuAppend(&flags, "--inputs_precisions=\"");
    for (int i = 0; i < program->inputs; i++)
        npuAppend(&flags, i ? " %d:FP16" : "%d:FP16", i);
    npuAppend(&flags, "\" --inputs_layouts=\"");
    for (int i = 0; i < program->inputs; i++)
        npuAppend(&flags, i ? " %d:%s" : "%d:%s", i, layouts[program->nodes[i].rank]);
    npuAppend(&flags, "\" --outputs_precisions=\"");
    for (int r = 0; r < program->results; r++)
        npuAppend(&flags, r ? " %d:FP16" : "%d:FP16", r);
    npuAppend(&flags, "\" --outputs_layouts=\"");
    for (int r = 0; r < program->results; r++)
        npuAppend(&flags, r ? " %d:%s" : "%d:%s", r, layouts[program->nodes[program->resultNodes[r]].rank]);
    npuAppend(&flags, "\" --config NPU_PLATFORM=\"AUTO_DETECT\"");

    ze_graph_desc_2_t desc = {ZE_STRUCTURE_TYPE_GRAPH_DESC_2, NULL, ZE_GRAPH_FORMAT_NGRAPH_LITE, irSize, ir,
                              flags.text, 0};
    NpuResult r = npu.graph->pfnCreate2(npu.context, npu.device, &desc, &graph);
    free(flags.text);
    if (r != 0)
    {
        npuBuildLog(graph);
        fprintf(stderr, "tslang npu: for %s\n", key);
        npuStop("the NPU's compiler refused the graph", r);
    }

    *input = ir;
    if (npuVerbose())
        fprintf(stderr, "tslang npu: %s compiled in %.1f ms\n", key, npuNow() - start);
    npuWriteCache(graph, key);
    return graph;
}

static int npuOneOf(const char *type, const char *const *names)
{
    for (; *names; names++)
        if (strcmp(type, *names) == 0)
            return 1;
    return 0;
}

// element by element, their operands broadcast
static const char *const npuEachOperations[] = {
    "Add",     "Subtract",  "Multiply",  "Divide",       "Power",      "Maximum",   "Minimum",    "Negative",
    "Abs",     "Sqrt",      "Exp",       "Log",      "Tanh",       "Sigmoid",   "Relu",       "Floor",
    "Ceiling", "Gelu",      "Greater",   "GreaterEqual", "Less",       "LessEqual", "Equal",      "NotEqual",
    "Select",  "LogicalOr", "LogicalAnd", "LogicalNot",  "Convert",    NULL};

// ---- long lines, laid out in rows
//
// The NPU's compiler (8.5) makes a slow graph of element-wise operations on a long array of one dimension, as every
// npuLaunch's is: a * b + 1 of 1,000,000 elements takes 5.9 ms, of [1954, 512] 0.6 ms (#1729; of 1,048,576, 1.2 ms).
// So where a program is of such operations alone, and its inputs are lines of as many elements each (or of one), its
// graph is made for rows of NPU_ROW elements. The last row may have elements past the line's end: whatever is there is
// computed with, and not copied out. The width matters little (128 to 4096 measured), and below NPU_LINE_MIN so do
// rows.
#define NPU_ROW 512
#define NPU_LINE_MIN 4096

// the elements of the lines a program computes with, 0 when it is not one to lay out in rows
static int64_t npuLineOf(const NpuProgram *program)
{
    int64_t line = 0;
    for (int i = 0; i < program->count; i++)
    {
        const NpuNode *node = &program->nodes[i];
        int64_t elements = npuElementsOf(node);
        if (i >= program->inputs)
        {
            // (numbers have no dimensions; any other constant is one an operation with axes takes)
            int number = !node->type && node->rank == 0 && !node->axisConstant && !node->sequence && !node->causalMask;
            if (!number && (!node->type || node->secondOutput || !npuOneOf(node->type, npuEachOperations)))
                return 0;
        }
        if (elements == 1)
            continue;
        // [n], [1, n], [n, 1]: one dimension is all of it
        int whole = 0;
        for (int d = 0; d < node->rank; d++)
            whole |= node->dims[d] == elements;
        if (!whole || (line && line != elements))
            return 0;
        line = elements;
    }

    for (int r = 0; r < program->results; r++)
        if (npuElementsOf(&program->nodes[program->resultNodes[r]]) != line)
            return 0;
    return line >= NPU_LINE_MIN ? line : 0;
}

// ---- an input's reshapes, transposes and slices, done as it is copied in
//
// The NPU's compiler (8.5) moves the reordering of an operand across an element-wise operation, and with some shapes
// gets it wrong: x [2, 4, 4, 1] * npuReshape(k, [2, 4, 1, 1]) of k [2, 4, 1] multiplies by k's elements in another
// order, with no error (#1572). Operands given as the graph's inputs, in the shapes the operation takes them, are
// right. So where an element-wise operation takes an input through reshapes, transposes and slices alone, the graph
// has an input of what they leave, and the runtime does them.

static int npuIsView(const NpuNode *node)
{
    return node->type && (strcmp(node->type, "Reshape") == 0 || strcmp(node->type, "Transpose") == 0 ||
                          strcmp(node->type, "StridedSlice") == 0);
}

// the operations whose views of inputs are folded
static int npuTakesViews(const NpuNode *node)
{
    return node->type && !node->secondOutput &&
           (npuOneOf(node->type, npuEachOperations) || strcmp(node->type, "MaxPool") == 0 ||
            strcmp(node->type, "AvgPool") == 0);
}

// the input `node` is a view of, -1 when it is an input itself, or of something computed
static int npuViewedInput(const NpuProgram *program, int node)
{
    if (!npuIsView(&program->nodes[node]) || program->nodes[node].rank < 1 ||
        program->nodes[node].rank > NPU_MAX_RANK || npuElementsOf(&program->nodes[node]) > INT32_MAX)
        return -1;
    while (npuIsView(&program->nodes[node]))
        node = program->nodes[node].operands[0];
    return node < program->inputs && npuElementsOf(&program->nodes[node]) <= INT32_MAX ? node : -1;
}

// the views of inputs that element-wise operations take: how many, 0 when they are more inputs than a graph has
static int npuFoldedViews(const NpuProgram *program, int *views)
{
    int count = 0;
    for (int i = program->inputs; i < program->count; i++)
    {
        const NpuNode *node = &program->nodes[i];
        if (!npuTakesViews(node))
            continue;
        for (int o = 0; o < node->arity; o++)
        {
            int known = npuViewedInput(program, node->operands[o]) < 0;
            for (int v = 0; v < count && !known; v++)
                known = views[v] == node->operands[o];
            if (known)
                continue;
            if (program->inputs + count == NPU_MAX_INPUTS)
                return 0;
            views[count++] = node->operands[o];
        }
    }
    return count;
}

// the elements of its input a view has, in its order; NULL when they are all of them in theirs
static int32_t *npuViewIndices(const NpuProgram *program, int view)
{
    const NpuNode *node = &program->nodes[view];
    size_t count = (size_t)npuElementsOf(node);
    int32_t *indices = malloc((count ? count : 1) * sizeof(int32_t));
    if (!indices)
        npuStop("out of memory", 0);
    for (size_t i = 0; i < count; i++)
        indices[i] = (int32_t)i;

    // from the last view back to the input: an element's place in what each view takes
    for (; npuIsView(node); node = &program->nodes[node->operands[0]])
    {
        if (strcmp(node->type, "Reshape") == 0)
            continue;
        const NpuNode *from = &program->nodes[node->operands[0]];
        const int64_t *begin = program->nodes[node->operands[1]].values; // (a transpose's order)
        const int64_t *step = node->arity > 3 ? program->nodes[node->operands[3]].values : NULL;
        int64_t strides[NPU_NODE_RANK], stride = 1;
        for (int d = from->rank - 1; d >= 0; d--)
        {
            strides[d] = stride;
            stride *= from->dims[d];
        }
        for (size_t i = 0; i < count; i++)
        {
            int64_t rest = indices[i], at = 0;
            for (int d = node->rank - 1; d >= 0; d--)
            {
                int64_t place = rest % node->dims[d];
                rest /= node->dims[d];
                at += step ? (begin[d] + place * step[d]) * strides[d] : place * strides[begin[d]];
            }
            indices[i] = (int32_t)at;
        }
    }

    if (count == (size_t)npuElementsOf(node))
    {
        size_t same = 0;
        while (same < count && indices[same] == (int32_t)same)
            same++;
        if (same == count)
        {
            free(indices);
            return NULL;
        }
    }
    return indices;
}

// the program with each such view an input of its own, after the inputs still used, and what each input is made from
static void npuFoldInputs(NpuProgram *program, int *sources, int32_t **indices)
{
    int views[NPU_MAX_INPUTS];
    int count = npuFoldedViews(program, views);
    for (int i = 0; i < program->inputs; i++)
    {
        sources[i] = i;
        indices[i] = NULL;
    }
    if (count == 0)
        return;

    NpuProgram *whole = malloc(sizeof(NpuProgram));
    if (!whole)
        npuStop("out of memory", 0);
    memcpy(whole, program, sizeof(NpuProgram));

    // the element-wise operations' operands: view v is node whole->count + v until all are numbered again
    static NPU_THREAD_LOCAL int number[NPU_MAX_NODES];
    static NPU_THREAD_LOCAL char used[NPU_MAX_NODES];
    memset(used, 0, sizeof(used));
    for (int r = 0; r < whole->results; r++)
        used[whole->resultNodes[r]] = 1;
    for (int i = whole->count - 1; i >= whole->inputs; i--)
    {
        NpuNode *node = &whole->nodes[i];
        if (!used[i])
            continue;
        int takes = npuTakesViews(node);
        for (int o = 0; o < node->arity; o++)
        {
            for (int v = 0; takes && v < count; v++)
                if (node->operands[o] == views[v])
                {
                    node->operands[o] = whole->count + v;
                    break;
                }
            if (node->operands[o] < whole->count)
                used[node->operands[o]] = 1;
        }
    }

    program->count = 0;
    for (int i = 0; i < whole->inputs; i++)
        if (used[i])
        {
            sources[program->count] = i;
            number[i] = program->count;
            program->nodes[program->count] = whole->nodes[i];
            program->nodes[program->count].input = program->count;
            program->count++;
        }
    int first = program->count;
    for (int v = 0; v < count; v++)
    {
        const NpuNode *view = &whole->nodes[views[v]];
        NpuNode *input = &program->nodes[program->count];
        memset(input, 0, sizeof(*input));
        input->input = program->count;
        input->rank = view->rank;
        memcpy(input->dims, view->dims, sizeof(input->dims));
        sources[program->count] = npuViewedInput(whole, views[v]);
        indices[program->count] = npuViewIndices(whole, views[v]);
        program->count++;
    }
    program->inputs = program->count;
    for (int i = whole->inputs; i < whole->count; i++)
        if (used[i])
        {
            NpuNode *node = &program->nodes[program->count];
            *node = whole->nodes[i];
            for (int o = 0; o < node->arity; o++)
            {
                int from = node->operands[o];
                node->operands[o] = from >= whole->count ? first + from - whole->count : number[from];
            }
            number[i] = program->count++;
        }
    for (int r = 0; r < whole->results; r++)
        program->resultNodes[r] = number[whole->resultNodes[r]];
    free(whole);
}

// the graph's input i, from the call's array it is made of
static void npuCopyIn(const NpuGraph *entry, int i, const char *data)
{
    const int32_t *indices = entry->indices[i];
    if (!indices)
    {
        memcpy(entry->buffers[i], data, entry->inputBytes[i]);
        return;
    }
    uint16_t *to = entry->buffers[i];
    const uint16_t *from = (const uint16_t *)data;
    size_t count = entry->inputBytes[i] / 2;
    for (size_t e = 0; e < count; e++)
        to[e] = from[indices[e]];
}

static void npuDropGraph(NpuGraph *entry)
{
    for (int b = 0; b < entry->boundCount; b++)
        npu.zeCommandListDestroy(entry->bound[b].list);
    free(entry->bound);
    if (entry->list)
        npu.zeCommandListDestroy(entry->list);
    if (entry->graph)
        npu.graph->pfnDestroy(entry->graph);
    free(entry->input);
    free(entry->key);
    free(entry->program);
    for (int i = 0; i < NPU_MAX_INPUTS; i++)
        free(entry->indices[i]);
    for (int i = 0; i < NPU_MAX_INPUTS + NPU_MAX_RESULTS; i++)
        if (entry->buffers[i])
            npu.zeMemFree(npu.context, entry->buffers[i]);
    memset(entry, 0, sizeof(*entry));
}

static NpuGraph *npuGraphFor(NpuProgram *program, const char *key)
{
    NpuGraph *free_ = NULL, *oldest = NULL;
    for (int i = 0; i < NPU_GRAPHS; i++)
    {
        NpuGraph *entry = &npuGraphs[i];
        if (entry->graph && strcmp(entry->key, key) == 0)
        {
            entry->lastUse = ++npuUses;
            return entry;
        }
        if (!entry->graph && !free_)
            free_ = entry;
        if (entry->graph && (!oldest || entry->lastUse < oldest->lastUse))
            oldest = entry;
    }

    NpuGraph *entry = free_;
    if (!entry)
    {
        npuDropGraph(oldest);
        entry = oldest;
    }

    size_t given[NPU_MAX_INPUTS];
    for (int i = 0; i < program->inputs; i++)
        given[i] = (size_t)npuElements(&program->nodes[i]) * 2;
    // (a line's rows may be longer than it)
    for (int i = 0; i < program->inputs && program->line; i++)
        if (given[i] > (size_t)program->line * 2)
            given[i] = (size_t)program->line * 2;
    npuFoldInputs(program, entry->sources, entry->indices);
    for (int i = 0; i < program->inputs; i++)
        entry->sourceBytes[i] = given[entry->sources[i]];
    entry->graph = npuCreateGraph(program, key, &entry->input);
    entry->key = malloc(strlen(key) + 1);
    if (!entry->key)
        npuStop("out of memory", 0);
    strcpy(entry->key, key);
    entry->inputs = program->inputs;
    entry->results = program->results;
    entry->lastUse = ++npuUses;

    ze_graph_properties_t properties = {ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES, NULL, 0};
    NPU(npu.graph->pfnGetProperties(entry->graph, &properties), "pfnGetProperties failed");
    if (properties.numGraphArgs != (uint32_t)(program->inputs + program->results))
        npuStop("the graph does not have an argument per input and result", (NpuResult)properties.numGraphArgs);

    for (int i = 0; i < program->inputs + program->results; i++)
    {
        const NpuNode *node = i < program->inputs ? &program->nodes[i]
                                                  : &program->nodes[program->resultNodes[i - program->inputs]];
        size_t bytes = (size_t)npuElements(node) * 2;
        size_t used = program->line && bytes > (size_t)program->line * 2 ? (size_t)program->line * 2 : bytes;
        if (i < program->inputs)
            entry->inputBytes[i] = used;
        else
            entry->outputBytes[i - program->inputs] = used;
        ze_host_mem_alloc_desc_t hostDesc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, NULL, 0};
        NPU(npu.zeMemAllocHost(npu.context, &hostDesc, bytes ? bytes : 2, 4096, &entry->buffers[i]),
            "zeMemAllocHost failed");
        memset((char *)entry->buffers[i] + used, 0, bytes - used);
        NPU(npu.graph->pfnSetArgumentValue(entry->graph, (uint32_t)i, entry->buffers[i]), "pfnSetArgumentValue failed");
    }

    // initialized once (its weights, and the NPU's own setup), by the call or a command list
    ze_graph_properties_2_t properties2 = {ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2, NULL, 0, 0};
    NPU(npu.graph->pfnGetProperties2(entry->graph, &properties2), "pfnGetProperties2 failed");
    if (properties2.initStageRequired & ZE_GRAPH_STAGE_INITIALIZE)
        NPU(npu.graph->pfnGraphInitialize(entry->graph), "pfnGraphInitialize failed");

    ze_command_list_desc_t listDesc = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, NULL, npu.ordinal, 0};
    if (properties2.initStageRequired & ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE)
    {
        ze_handle init;
        NPU(npu.zeCommandListCreate(npu.context, npu.device, &listDesc, &init), "zeCommandListCreate failed");
        NPU(npu.graph->pfnAppendGraphInitialize(init, entry->graph, NULL, 0, NULL), "pfnAppendGraphInitialize failed");
        NPU(npu.zeCommandListClose(init), "zeCommandListClose failed");
        NPU(npu.zeCommandQueueExecuteCommandLists(npu.queue, 1, &init, NULL), "initializing the graph");
        NPU(npu.zeCommandQueueSynchronize(npu.queue, UINT64_MAX), "initializing the graph");
        npu.zeCommandListDestroy(init);
    }

    NPU(npu.zeCommandListCreate(npu.context, npu.device, &listDesc, &entry->list), "zeCommandListCreate failed");
    NPU(npu.graph->pfnAppendGraphExecute(entry->list, entry->graph, NULL, NULL, 0, NULL),
        "pfnAppendGraphExecute failed");
    NPU(npu.zeCommandListClose(entry->list), "zeCommandListClose failed");
    return entry;
}

// ---- NpuArray: arrays in memory the NPU reads itself, for as long as the program keeps them
//
// npuArray(a) / npuArray(n) make one (MLIRGenImpl::mlirGenNpuArray): its elements are in host memory of Level Zero's,
// which a graph takes as an input where it is. A call is given its view (__tslang_npu_array_view), an f16[] like any
// other: everything that copies from or to an array does so with it, and only a call run whole takes the memory itself
// (npuRunCall), by a command list recorded for those inputs and kept (npuBoundList). Results are always copied out of
// the graph's own buffers, so a call may write an NpuArray it reads.
//
// The program holds a handle, the runtime a record, as a GpuArray's (GpuRuntime.c): under -mm=gc the handle is the
// collector's, the record's `link` cleared when it is gone, and npuArraySweep, at the next npuArray, gives the memory
// back; under -mm=rc and own the handle is a counted block whose last release does (__tslang_npu_array_release).
//
// A view's memory must stay until the call is run, at its group's end maybe, though the program may hold the handle no
// longer: the thread keeps its views, each a pin of its array, until no call of its own waits (npuViewsDone).
typedef struct
{
    void *(*alloc)(size_t);                          // GC_malloc_atomic, or __tslang_npu_array_counted_alloc
    int (*link)(void **link, const void *object);    // GC_general_register_disappearing_link, or NULL
    void (*collect)(void);                           // GC_gcollect, or NULL
} NpuCollector;

typedef struct NpuArray
{
    void *link;            // the program's handle; NULL when it is gone
    struct NpuArray *next; // every record, for npuArraySweep
    int freed;             // npuFree'd: the memory goes when nothing has it pinned
    volatile long pins;    // the views calls not run yet have
    size_t bytes;
    int64_t word;          // a heap block's header, before the array's: immortal (Defines.h, HEAP_BLOCK_IMMORTAL), so
                           // that -mm=rc's and own's retains and releases of the view leave it alone
    TsArray view;
} NpuArray;

typedef struct
{
    uint32_t magic;
    NpuArray *array;
} NpuArrayHandle;

#define NPU_ARRAY_MAGIC 0x4e505541u // "NPUA"

static NpuArray *npuArrays;
static size_t npuArrayBytes, npuArrayBytesSinceCollect, npuArrayBytesAfterCollect;
#define NPU_ARRAY_COLLECT_MIN ((size_t)256 << 20)

static NPU_THREAD_LOCAL NpuArray **npuViews;
static NPU_THREAD_LOCAL int npuViewCount, npuViewRoom;

static void npuPin(NpuArray *array, long by)
{
#ifdef _WIN32
    InterlockedExchangeAdd(&array->pins, by);
#else
    __atomic_fetch_add(&array->pins, by, __ATOMIC_SEQ_CST);
#endif
}

static void npuViewsDone(void)
{
    for (int v = 0; v < npuViewCount; v++)
        npuPin(npuViews[v], -1);
    npuViewCount = 0;
}

// whether the memory is the start of an NpuArray's this thread's calls were given
static int npuIsArrayMemory(const void *data)
{
    for (int v = 0; v < npuViewCount; v++)
        if (npuViews[v]->view.data == data)
            return 1;
    return 0;
}

static NpuArray *npuArrayCheck(void *given, const char *what)
{
    NpuArrayHandle *handle = (NpuArrayHandle *)given;
    if (!handle || handle->magic != NPU_ARRAY_MAGIC)
    {
        fprintf(stderr, "tslang npu: %s was given an NpuArray that npuArray() did not make (%s)\n", what,
                handle ? "not one" : "null");
        exit(1);
    }
    if (handle->array->freed)
    {
        fprintf(stderr, "tslang npu: %s was given an NpuArray after npuFree()\n", what);
        exit(1);
    }
    return handle->array;
}

// the array's memory given back; first the command lists that take it, as its address may be another array's next
static void npuArrayDrop(NpuArray *array)
{
    if (!array->view.data)
        return;
    for (int g = 0; g < NPU_GRAPHS; g++)
    {
        NpuGraph *entry = &npuGraphs[g];
        for (int b = 0; b < entry->boundCount; b++)
        {
            int takes = 0;
            for (int i = 0; i < entry->inputs; i++)
                takes |= entry->bound[b].arguments[i] == array->view.data;
            if (takes)
            {
                npu.zeCommandListDestroy(entry->bound[b].list);
                entry->bound[b--] = entry->bound[--entry->boundCount];
            }
        }
    }
    npu.zeMemFree(npu.context, array->view.data);
    array->view.data = NULL;
    npuArrayBytes -= array->bytes;
}

// the memory of the NpuArrays the program no longer holds, or has freed, given back
static void npuArraySweep(void)
{
    for (NpuArray **at = &npuArrays; *at;)
    {
        NpuArray *array = *at;
        int held = *(void *volatile *)&array->link != NULL;
        if (array->pins == 0 && (array->freed || !held))
            npuArrayDrop(array);
        if (held || array->view.data)
        {
            at = &array->next;
            continue;
        }
        *at = array->next;
        free(array);
    }
}

static void npuArrayCollect(const NpuCollector *collector)
{
    if (collector->collect)
        collector->collect();
    npuArraySweep();
    npuArrayBytesSinceCollect = 0;
    npuArrayBytesAfterCollect = npuArrayBytes;
}

// most lists a graph keeps: a model's layers, each with weights of its own, are one graph with a list a layer
#define NPU_BOUND_LISTS 256

// the graph's execution with these inputs: recorded at its first call, and kept until one of the arrays is freed or
// the graph is dropped
static ze_handle npuBoundList(NpuGraph *entry, void *const *arguments)
{
    size_t size = sizeof(void *) * (size_t)entry->inputs;
    NpuBoundList *oldest = NULL;
    for (int b = 0; b < entry->boundCount; b++)
    {
        NpuBoundList *bound = &entry->bound[b];
        if (memcmp(bound->arguments, arguments, size) == 0)
        {
            bound->lastUse = ++npuUses;
            return bound->list;
        }
        if (!oldest || bound->lastUse < oldest->lastUse)
            oldest = bound;
    }

    NpuBoundList *bound = oldest;
    if (entry->boundCount == NPU_BOUND_LISTS)
        npu.zeCommandListDestroy(bound->list);
    else
    {
        if (entry->boundCount == entry->boundRoom)
        {
            entry->boundRoom = entry->boundRoom ? entry->boundRoom * 2 : 4;
            entry->bound = realloc(entry->bound, sizeof(NpuBoundList) * (size_t)entry->boundRoom);
            if (!entry->bound)
                npuStop("out of memory", 0);
        }
        bound = &entry->bound[entry->boundCount++];
    }

    memcpy(bound->arguments, arguments, size);
    bound->lastUse = ++npuUses;
    // (a list keeps the arguments the graph had when it was recorded: all are set each time)
    for (int i = 0; i < entry->inputs + entry->results; i++)
        NPU(npu.graph->pfnSetArgumentValue(entry->graph, (uint32_t)i,
                                           i < entry->inputs ? arguments[i] : entry->buffers[i]),
            "pfnSetArgumentValue failed");
    ze_command_list_desc_t listDesc = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, NULL, npu.ordinal, 0};
    NPU(npu.zeCommandListCreate(npu.context, npu.device, &listDesc, &bound->list), "zeCommandListCreate failed");
    NPU(npu.graph->pfnAppendGraphExecute(bound->list, entry->graph, NULL, NULL, 0, NULL),
        "pfnAppendGraphExecute failed");
    NPU(npu.zeCommandListClose(bound->list), "zeCommandListClose failed");
    return bound->list;
}

// ---- a call: begin(program), an input at a time, end(result); the lock held from begin to end

static struct
{
    const char *program;
    int inputs;
    TsArray *arrays[NPU_MAX_INPUTS];
    int ranks[NPU_MAX_INPUTS];
    int64_t dims[NPU_MAX_INPUTS][NPU_MAX_RANK];
    int outputs;                         // the results after the first (npuRunOutput), in order
    TsArray *others[NPU_MAX_RESULTS - 1];
    uint16_t numbers[NPU_MAX_INPUTS];    // a number given as an input (npuLaunch's): an f16, and its array of one
    TsArray numberArrays[NPU_MAX_INPUTS];
    int owned;                           // inputs the runtime made (windows, masks): their arrays and storage
    TsArray ownedArrays[NPU_MAX_INPUTS];
    int windows;                         // the arrays windows were copied from: none may be a result
    const char *windowData[2 * NPU_MAX_INPUTS]; // (a gather's array and its index array, two each)
    int64_t windowBytes[2 * NPU_MAX_INPUTS];
} npuCall;

static void npuNoNpu(void)
{
    if (!npuInit())
    {
        fprintf(stderr, "tslang npu: no NPU to run on: %s\n", npu.reason);
        exit(1);
    }
}

// ---- a batch too big to compile whole, run in slices
//
// The NPU's compiler takes each matrix of a batch on its own where both operands are batches (attention's two
// products), about 5 ms each and more the more there are: a transformer's 1000 sequences of 4 heads took 28 minutes
// to compile, 64 of them 6 seconds. So where a graph has more such matrices than this, and each element of the batch
// (the first axis) is computed from that element alone, the graph is made for a part of the batch and run once for
// each part.
#define NPU_BATCH_MATRICES 1024

// whether every result's elements along the first axis (`batch` of them) are each made of the inputs' elements at the
// same place alone, or of inputs all share: `batched` says which inputs those are. Only operations known to keep
// them apart, so 0 for any other; `matrices` is the count above
static int npuBatchApart(const NpuProgram *program, int64_t batch, int *batched, int64_t *matrices)
{
    static const char *const along[] = {"MVN", "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", NULL};
    static NPU_THREAD_LOCAL char apart[NPU_MAX_NODES]; // 1: of the batch, its first axis the batch's
    *matrices = 0;
    for (int i = 0; i < program->count; i++)
    {
        const NpuNode *node = &program->nodes[i];
        apart[i] = 0;
        if (i < program->inputs)
        {
            apart[i] = node->rank >= 2 && node->dims[0] == batch;
            batched[i] = apart[i];
            continue;
        }

        int any = 0;
        for (int o = 0; o < node->arity; o++)
            any |= apart[node->operands[o]];
        if (!any)
            continue;
        if (node->secondOutput || node->rank < 1 || node->dims[0] != batch)
            return 0;

        const NpuNode *first = &program->nodes[node->operands[0]];
        const NpuNode *second = node->arity > 1 ? &program->nodes[node->operands[1]] : NULL;
        int isProduct = strcmp(node->type, "MatMul") == 0;
        if (isProduct || npuOneOf(node->type, npuEachOperations))
        {
            // one of the batch lines its first axis up with the result's; one all share has none there
            for (int o = 0; o < node->arity; o++)
            {
                const NpuNode *operand = &program->nodes[node->operands[o]];
                if (apart[node->operands[o]] ? operand->rank != node->rank
                                             : operand->rank == node->rank && operand->dims[0] != 1)
                    return 0;
            }
            if (isProduct)
            {
                if (node->rank < 3)
                    return 0;
                int64_t count = 1;
                for (int d = 0; d < node->rank - 2; d++)
                    count *= node->dims[d];
                if (apart[node->operands[0]] && apart[node->operands[1]])
                    *matrices += count;
            }
        }
        else if (strcmp(node->type, "Softmax") == 0) // (along the last axis)
        {
            if (node->rank < 2)
                return 0;
        }
        else if (npuOneOf(node->type, along))
        {
            if (!apart[node->operands[0]])
                return 0;
            for (int a = 0; a < second->valueCount; a++)
                if (second->values[a] == 0 || second->values[a] == -first->rank)
                    return 0;
        }
        else if (strcmp(node->type, "Reshape") == 0 || strcmp(node->type, "StridedSlice") == 0)
        {
            // (the first axis as it was, so each element's own are reshaped or cut)
            if (!apart[node->operands[0]])
                return 0;
        }
        else if (strcmp(node->type, "Transpose") == 0)
        {
            if (!apart[node->operands[0]] || second->valueCount < 1 || second->values[0] != 0)
                return 0;
        }
        else if (strcmp(node->type, "Concat") == 0)
        {
            for (int o = 0; o < node->arity; o++)
                if (!apart[node->operands[o]])
                    return 0;
            if (node->axis == 0)
                return 0;
        }
        else if (strcmp(node->type, "Gather") == 0)
        {
            // rows of a table all share (an embedding), by the batch's indices
            const NpuNode *axis = &program->nodes[node->operands[2]];
            if (apart[node->operands[0]] || !apart[node->operands[1]] || axis->valueCount != 1 ||
                axis->values[0] != 0)
                return 0;
        }
        else
            return 0;
        apart[i] = 1;
    }

    for (int r = 0; r < program->results; r++)
        if (!apart[program->resultNodes[r]])
            return 0;
    return 1;
}

// how many of the batch a graph is made for, 0 for all: `part` is then the program for so many, `dims` its inputs'
static int64_t npuBatchPart(const NpuProgram *program, NpuProgram *part, int64_t (*dims)[NPU_MAX_RANK], int *batched)
{
    const NpuNode *output = &program->nodes[program->resultNodes[0]];
    int64_t batch = output->rank ? output->dims[0] : 0, matrices;
    if (batch < 2 || !npuBatchApart(program, batch, batched, &matrices) || matrices <= NPU_BATCH_MATRICES)
        return 0;

    int64_t size = NPU_BATCH_MATRICES / (matrices / batch);
    if (size < 1)
        size = 1;
    for (int i = 0; i < npuCall.inputs; i++)
    {
        memcpy(dims[i], npuCall.dims[i], sizeof(dims[i]));
        if (batched[i])
            dims[i][0] = size;
    }

    // the same operations, each of the batch `size` of them and the others as they were: sizes the program writes
    // (a reshape to [1000, ...]) are not, and then it is compiled whole
    if (!npuParseProgram(part, npuCall.program, npuCall.inputs, npuCall.ranks,
                         (const int64_t(*)[NPU_MAX_RANK])dims) ||
        part->count != program->count || part->results != program->results)
        return 0;
    for (int i = 0; i < program->count; i++)
    {
        const NpuNode *whole = &program->nodes[i], *cut = &part->nodes[i];
        if (whole->rank != cut->rank || (whole->type && (!cut->type || strcmp(whole->type, cut->type) != 0)))
            return 0;
        for (int d = 0; d < whole->rank; d++)
            if (whole->dims[d] != cut->dims[d] && (d != 0 || whole->dims[d] != batch || cut->dims[d] != size))
                return 0;
    }
    for (int r = 0; r < program->results; r++)
        if (part->nodes[part->resultNodes[r]].dims[0] != size)
            return 0;
    return size;
}

static int npuOverlap(const char *a, int64_t aBytes, const char *b, int64_t bBytes);

// ---- a graph cut where an element-wise operation takes a view of something computed
//
// The compiler's mistake npuFoldInputs keeps inputs from (#1572) is made with a value computed in the graph too, and
// no rule of shapes tells when: an operation of two arrays of [4, 3, 32, 3] was wrong. So such a value is computed by
// a graph of its own, and is an input of the next one, which npuFoldInputs then gives its final shape.
#define NPU_MAX_STAGES 12 // (npuGraphs keeps 16 graphs)

typedef struct
{
    NpuProgram *program;
    int inputs[NPU_MAX_INPUTS]; // each the whole program's node: one of its inputs, or a value an earlier stage made
    int results[NPU_MAX_RESULTS];
} NpuStage;

// the operand of an element-wise operation that takes no other but numbers (relu(x), x * 2), -1 for other operations.
// The compiler gets such an operation right, but moves a reordering through it to the next one
static int npuOnlyOperand(const NpuProgram *program, const NpuNode *node)
{
    if (!node->type || node->secondOutput || !npuOneOf(node->type, npuEachOperations))
        return -1;
    int only = -1;
    for (int o = 0; o < node->arity; o++)
    {
        const NpuNode *operand = &program->nodes[node->operands[o]];
        if (node->operands[o] >= program->inputs && !operand->type && operand->rank == 0)
            continue;
        if (only >= 0)
            return -1;
        only = node->operands[o];
    }
    return only;
}

// what the nearest view at or below `node` is a view of, looking through such operations: -1 when there is none
static int npuViewed(const NpuProgram *program, int node)
{
    while (!npuIsView(&program->nodes[node]))
    {
        node = npuOnlyOperand(program, &program->nodes[node]);
        if (node < 0)
            return -1;
    }
    while (npuIsView(&program->nodes[node]))
        node = program->nodes[node].operands[0];
    return node;
}

// whether a graph can make the node as a result and another take it as an input
static int npuCrosses(const NpuNode *node)
{
    return node->type && !node->boolean && !node->integer && !npuIsView(node) && node->rank >= 1 &&
           node->rank <= NPU_MAX_RANK;
}

// whether an operation of two arrays stretches one of them, the result's last size 1: relu(x) * w of [4, 2, 3, 1] and
// [4, 2, 1, 1] is wrong with no view, and right when relu(x) is an input
static int npuStretchesBeforeOne(const NpuProgram *program, const NpuNode *node)
{
    if (node->rank < 3 || node->dims[node->rank - 1] != 1)
        return 0;
    for (int o = 0; o < node->arity; o++)
    {
        const NpuNode *operand = &program->nodes[node->operands[o]];
        if (operand->rank && npuElementsOf(operand) != npuElementsOf(node))
            return 1;
    }
    return 0;
}

// the stages of the program in the order they run, 0 when it is not cut
static int npuStages(const NpuProgram *program, NpuStage *stages)
{
    static NPU_THREAD_LOCAL int level[NPU_MAX_NODES], number[NPU_MAX_NODES];
    static NPU_THREAD_LOCAL char used[NPU_MAX_NODES], needed[NPU_MAX_NODES], crosses[NPU_MAX_NODES];
    int last = 0;
    memset(crosses, 0, sizeof(crosses)); // made by a stage of its own for an operation that takes it
    for (int i = 0; i < program->count; i++)
    {
        const NpuNode *node = &program->nodes[i];
        level[i] = 0;
        int takes = node->type && !node->secondOutput && npuOneOf(node->type, npuEachOperations) &&
                    npuOnlyOperand(program, node) < 0;
        int stretches = takes && npuStretchesBeforeOne(program, node);
        for (int o = 0; o < node->arity; o++)
        {
            int operand = node->operands[o], at = level[operand];
            int viewed = takes ? npuViewed(program, operand) : -1;
            // a product of a view of x * 2: wrong at some small sizes, and only of a multiplication by a number
            if (node->type && strcmp(node->type, "MatMul") == 0 && npuIsView(&program->nodes[operand]))
            {
                viewed = npuViewed(program, operand);
                const NpuNode *scaled = &program->nodes[viewed];
                if (!scaled->type || (strcmp(scaled->type, "Multiply") != 0 && strcmp(scaled->type, "Divide") != 0) ||
                    npuOnlyOperand(program, scaled) < 0)
                    viewed = -1;
            }
            // a max pooling of an array padded with a number: made one of both, and the number forgotten
            if (node->type && strcmp(node->type, "MaxPool") == 0)
            {
                int padded = operand;
                while (npuIsView(&program->nodes[padded]))
                    padded = program->nodes[padded].operands[0];
                const NpuNode *pad = &program->nodes[padded];
                if (pad->type && strcmp(pad->type, "Pad") == 0 && pad->padMode == 'c')
                    viewed = padded;
            }
            if (viewed >= 0 && npuCrosses(&program->nodes[viewed]))
            {
                crosses[viewed] = 1;
                if (at < level[viewed] + 1)
                    at = level[viewed] + 1;
            }
            if (stretches && npuCrosses(&program->nodes[operand]))
            {
                crosses[operand] = 1;
                level[operand] = at;
                at++;
            }
            if (level[i] < at)
                level[i] = at;
        }
        if (last < level[i])
            last = level[i];
    }
    if (last == 0)
        return 0;

    // from the last stage to the first: a stage makes what later ones need of its level, from inputs, constants and
    // what earlier ones make
    memset(needed, 0, sizeof(needed));
    for (int r = 0; r < program->results; r++)
        needed[program->resultNodes[r]] = 1;
    int count = 0, failed = 0;
    for (int at = last; at >= 0 && !failed; at--)
        for (int from = program->inputs; from < program->count && !failed;)
        {
            int results[NPU_MAX_RESULTS], resultCount = 0;
            for (; from < program->count && resultCount < NPU_MAX_RESULTS; from++)
                if (needed[from] && level[from] == at)
                    results[resultCount++] = from;
            if (resultCount == 0)
                break;
            if (count == NPU_MAX_STAGES)
            {
                failed = 1;
                break;
            }

            // used: 1 an operation of this stage (or a constant), 2 an input of it
            memset(used, 0, sizeof(used));
            for (int r = 0; r < resultCount; r++)
                used[results[r]] = 1;
            for (int i = program->count - 1; i >= 0; i--)
            {
                const NpuNode *node = &program->nodes[i];
                if (!used[i])
                    continue;
                // (a condition, or an integer, is no graph's result: made again)
                if (i < program->inputs)
                    used[i] = 2;
                else if (level[i] < at && npuCrosses(node) && (crosses[i] || npuViewed(program, i) < 0))
                {
                    used[i] = 2;
                    needed[i] = 1;
                }
                else
                    for (int o = 0; o < node->arity; o++)
                        used[node->operands[o]] = 1;
            }

            NpuStage *stage = &stages[count];
            NpuProgram *made = stage->program = malloc(sizeof(NpuProgram));
            if (!made)
                npuStop("out of memory", 0);
            count++;
            made->count = 0;
            made->error[0] = 0;
            for (int i = 0; i < program->count && !failed; i++)
                if (used[i] == 2)
                {
                    if (made->count == NPU_MAX_INPUTS)
                    {
                        failed = 1;
                        break;
                    }
                    NpuNode *input = &made->nodes[made->count];
                    memset(input, 0, sizeof(*input));
                    input->input = made->count;
                    input->rank = program->nodes[i].rank;
                    memcpy(input->dims, program->nodes[i].dims, sizeof(input->dims));
                    stage->inputs[made->count] = i;
                    number[i] = made->count++;
                }
            made->inputs = made->count;
            for (int i = 0; i < program->count; i++)
                if (used[i] == 1)
                {
                    NpuNode *node = &made->nodes[made->count];
                    *node = program->nodes[i];
                    for (int o = 0; o < node->arity; o++)
                        node->operands[o] = number[node->operands[o]];
                    number[i] = made->count++;
                }
            made->results = resultCount;
            for (int r = 0; r < resultCount; r++)
            {
                stage->results[r] = results[r];
                made->resultNodes[r] = number[results[r]];
            }
            failed |= made->inputs == 0;
        }

    if (failed || count < 2)
    {
        for (int s = 0; s < count; s++)
            free(stages[s].program);
        return 0;
    }
    for (int s = 0; s < count / 2; s++)
    {
        NpuStage other = stages[s];
        stages[s] = stages[count - 1 - s];
        stages[count - 1 - s] = other;
    }
    return count;
}

// the stages run, for each part of the batch (one, `size` 0, when it is not cut in parts); the results are written
// when all are made, as one may be an input's array
static void npuRunStages(const NpuProgram *program, NpuStage *stages, int count, char *key, size_t keySize,
                         TsArray **results, const int *batched, int64_t size, int64_t batch)
{
    static NPU_THREAD_LOCAL char *values[NPU_MAX_NODES]; // what the stages made
    char *whole[NPU_MAX_RESULTS];
    memset(values, 0, sizeof(values));
    int64_t parts = size ? (batch + size - 1) / size : 1;
    double start = npuNow();
    size_t keyLength = strlen(key);
    for (int r = 0; r < program->results; r++)
    {
        size_t bytes = (size_t)npuElements(&program->nodes[program->resultNodes[r]]) * 2;
        whole[r] = malloc(size ? bytes / (size_t)size * (size_t)batch : bytes);
        if (!whole[r])
            npuStop("out of memory", 0);
    }

    for (int64_t p = 0; p < parts; p++)
    {
        int64_t first = size && (p + 1) * size > batch ? batch - size : p * size;
        for (int s = 0; s < count; s++)
        {
            NpuStage *stage = &stages[s];
            snprintf(key + keyLength, keySize - keyLength, " stage %d of %d", s + 1, count);
            // (npuGraphFor changes the program of a graph it makes: no longer this one's inputs and results)
            NpuGraph *entry = npuGraphFor(stage->program, key);
            for (int i = 0; i < entry->inputs; i++)
            {
                int from = stage->inputs[entry->sources[i]];
                const char *data = values[from];
                if (from < program->inputs)
                {
                    data = (const char *)npuCall.arrays[from]->data;
                    if (size && batched[from])
                        data += entry->sourceBytes[i] / (size_t)size * (size_t)first;
                }
                npuCopyIn(entry, i, data);
            }
            NPU(npu.zeCommandQueueExecuteCommandLists(npu.queue, 1, &entry->list, NULL), "running the graph");
            NPU(npu.zeCommandQueueSynchronize(npu.queue, UINT64_MAX), "running the graph");
            for (int r = 0; r < entry->results; r++)
            {
                char **value = &values[stage->results[r]];
                if (!*value && !(*value = malloc(entry->outputBytes[r])))
                    npuStop("out of memory", 0);
                memcpy(*value, entry->buffers[entry->inputs + r], entry->outputBytes[r]);
            }
        }
        for (int r = 0; r < program->results; r++)
        {
            size_t bytes = (size_t)npuElements(&program->nodes[program->resultNodes[r]]) * 2;
            memcpy(whole[r] + (size ? bytes / (size_t)size * (size_t)first : 0), values[program->resultNodes[r]],
                   bytes);
        }
    }

    for (int r = 0; r < program->results; r++)
    {
        size_t bytes = (size_t)npuElements(&program->nodes[program->resultNodes[r]]) * 2;
        memcpy(results[r]->data, whole[r], size ? bytes / (size_t)size * (size_t)batch : bytes);
        free(whole[r]);
    }
    for (int i = 0; i < program->count; i++)
        free(values[i]);
    key[keyLength] = 0;
    if (npuVerbose())
        fprintf(stderr, "tslang npu: %s ran in %.3f ms, %d stages, %lld parts\n", key, npuNow() - start, count,
                (long long)parts);
}

// the graph run for the call's arrays, a call of it whole
static void npuRunGraph(NpuGraph *entry, TsArray *const *results)
{
    double start = npuNow();
    // an NpuArray's memory is the input itself (but one of whose elements the graph takes others, or in another order)
    void *arguments[NPU_MAX_INPUTS];
    int bound = 0;
    for (int i = 0; i < entry->inputs; i++)
    {
        void *data = npuCall.arrays[entry->sources[i]]->data;
        arguments[i] = entry->buffers[i];
        if (!entry->indices[i] && npuIsArrayMemory(data))
        {
            arguments[i] = data;
            bound++;
        }
        else
            npuCopyIn(entry, i, data);
    }
    ze_handle list = bound ? npuBoundList(entry, arguments) : entry->list;
    double copiedIn = npuNow();
    NPU(npu.zeCommandQueueExecuteCommandLists(npu.queue, 1, &list, NULL), "running the graph");
    NPU(npu.zeCommandQueueSynchronize(npu.queue, UINT64_MAX), "running the graph");
    double ran = npuNow();
    for (int r = 0; r < entry->results; r++)
        memcpy(results[r]->data, entry->buffers[entry->inputs + r], entry->outputBytes[r]);
    if (npuVerbose())
        fprintf(stderr, "tslang npu: %s ran in %.3f ms (in %.3f, graph %.3f, out %.3f)\n", entry->key, npuNow() - start,
                copiedIn - start, ran - copiedIn, npuNow() - ran);
}

// The same call is often made again, a model's layers one after another: its graph is found by the program and the
// sizes as they are given, with nothing parsed or worked out again. Only a call run whole, by one graph, is kept so.
static NpuGraph *npuGraphOfCall(void)
{
    for (int g = 0; g < NPU_GRAPHS; g++)
    {
        NpuGraph *entry = &npuGraphs[g];
        if (!entry->program || entry->callInputs != npuCall.inputs || entry->results != 1 + npuCall.outputs)
            continue;
        int same = 1;
        for (int i = 0; same && i < npuCall.inputs; i++)
        {
            same = entry->ranks[i] == npuCall.ranks[i];
            for (int d = 0; same && d < npuCall.ranks[i]; d++)
                same = entry->dims[i][d] == npuCall.dims[i][d];
        }
        if (same && strcmp(entry->program, npuCall.program) == 0)
            return entry;
    }
    return NULL;
}

static void npuKeepCall(NpuGraph *entry, const int64_t *elements)
{
    if (entry->program)
        return;
    entry->program = malloc(strlen(npuCall.program) + 1);
    if (!entry->program)
        npuStop("out of memory", 0);
    strcpy(entry->program, npuCall.program);
    entry->callInputs = npuCall.inputs;
    memcpy(entry->ranks, npuCall.ranks, sizeof(entry->ranks));
    memcpy(entry->dims, npuCall.dims, sizeof(entry->dims));
    memcpy(entry->elements, elements, sizeof(entry->elements));
}

// the graph of the call's program and inputs, run: its result copied to `result` (which the front end has not
// checked: its length is known here)
static void npuRunCall(TsArray *result, const char *what)
{
    NpuGraph *known = npuGraphOfCall();
    if (known)
    {
        TsArray *results[NPU_MAX_RESULTS] = {result};
        int fit = 1;
        for (int r = 0; r < known->results; r++)
        {
            if (r > 0)
                results[r] = npuCall.others[r - 1];
            fit &= results[r]->length >= known->elements[r];
        }
        // (a result that is too short is told of below)
        if (fit)
        {
            known->lastUse = ++npuUses;
            npuRunGraph(known, results);
            return;
        }
    }

    NpuProgram *program = malloc(sizeof(NpuProgram));
    if (!program)
        npuStop("out of memory", 0);
    if (!npuParseProgram(program, npuCall.program, npuCall.inputs, npuCall.ranks,
                         (const int64_t(*)[NPU_MAX_RANK])npuCall.dims))
    {
        fprintf(stderr, "tslang npu: %s: %s (program '%s')\n", what, program->error, npuCall.program);
        exit(1);
    }

    // the result arrays: the first, then the others in order, one a result the program leaves
    TsArray *results[NPU_MAX_RESULTS];
    results[0] = result;
    for (int r = 0; r < npuCall.outputs; r++)
        results[1 + r] = npuCall.others[r];
    if (program->results != 1 + npuCall.outputs)
    {
        fprintf(stderr, "tslang npu: %s: the program leaves %d results, for %d arrays (program '%s')\n", what,
                program->results, 1 + npuCall.outputs, npuCall.program);
        exit(1);
    }

    int empty = 0;
    int64_t elementsOf[NPU_MAX_RESULTS] = {0};
    for (int r = 0; r < program->results; r++)
    {
        const NpuNode *output = &program->nodes[program->resultNodes[r]];
        int64_t elements = elementsOf[r] = npuElements(output);
        if (results[r]->length < elements)
        {
            char shape[96];
            npuShapeText(shape, sizeof(shape), output);
            if (program->results == 1)
                fprintf(stderr, "tslang npu: %s: the result has %lld elements (%s), its array %lld\n", what,
                        (long long)elements, shape, (long long)results[r]->length);
            else
                fprintf(stderr, "tslang npu: %s: result %d has %lld elements (%s), its array %lld\n", what, r + 1,
                        (long long)elements, shape, (long long)results[r]->length);
            exit(1);
        }
        empty |= elements == 0;
    }

    // nothing to compute: an empty input or result (no graph of a 0-sized dimension)
    for (int i = 0; i < npuCall.inputs; i++)
        empty |= npuElements(&program->nodes[i]) == 0;
    if (empty)
    {
        free(program);
        return;
    }

    int batched[NPU_MAX_INPUTS] = {0};
    int64_t partDims[NPU_MAX_INPUTS][NPU_MAX_RANK];
    int ranks[NPU_MAX_INPUTS];
    memcpy(ranks, npuCall.ranks, sizeof(ranks));

    // a long line: the same program of its rows
    int64_t line = npuLineOf(program);
    if (line)
    {
        for (int i = 0; i < npuCall.inputs; i++)
        {
            int one = npuElements(&program->nodes[i]) == 1;
            ranks[i] = one ? 1 : 2;
            partDims[i][0] = one ? 1 : (line + NPU_ROW - 1) / NPU_ROW;
            partDims[i][1] = NPU_ROW;
        }
        if (!npuParseProgram(program, npuCall.program, npuCall.inputs, ranks, (const int64_t(*)[NPU_MAX_RANK])partDims))
            npuStop("a line's rows do not make the program its elements do", 0);
        program->line = line;
    }

    // a batch too big to compile whole: a graph of a part of it, run for each
    int64_t batch = 0, size = 0;
    NpuProgram *part = malloc(sizeof(NpuProgram));
    if (!part)
        npuStop("out of memory", 0);
    if (!line)
        size = npuBatchPart(program, part, partDims, batched);
    if (size)
    {
        batch = program->nodes[program->resultNodes[0]].dims[0];
        NpuProgram *whole = program;
        program = part;
        part = whole;
    }
    free(part);
    const int64_t(*graphDims)[NPU_MAX_RANK] =
        size || line ? (const int64_t(*)[NPU_MAX_RANK])partDims : (const int64_t(*)[NPU_MAX_RANK])npuCall.dims;

    // the key: the program and the shapes
    static char key[16384]; // (one call at a time: npuEnter)
    int at = snprintf(key, sizeof(key), "%s |", npuCall.program);
    for (int i = 0; i < npuCall.inputs && at < (int)sizeof(key); i++)
    {
        at += snprintf(key + at, sizeof(key) - at, " ");
        for (int d = 0; d < ranks[i] && at < (int)sizeof(key); d++)
            at += snprintf(key + at, sizeof(key) - at, d ? "x%lld" : "%lld", (long long)graphDims[i][d]);
    }
    // (lines of other lengths may have as many rows)
    if (line && at < (int)sizeof(key))
        at += snprintf(key + at, sizeof(key) - at, " of %lld", (long long)line);
    // (another graph than the program's own, and than one an earlier version kept on disk)
    int views[NPU_MAX_INPUTS];
    if (npuFoldedViews(program, views) && at < (int)sizeof(key))
        at += snprintf(key + at, sizeof(key) - at, " folded");
    if (program->keptRelus && at < (int)sizeof(key))
        at += snprintf(key + at, sizeof(key) - at, " relus");
    if (at >= (int)sizeof(key) - 32) // (a stage's number after it)
        npuStop("the program is too long", 0);

    npuNoNpu();
    NpuStage stages[NPU_MAX_STAGES];
    int stageCount = npuStages(program, stages);
    if (stageCount)
    {
        npuRunStages(program, stages, stageCount, key, sizeof(key), results, batched, size, batch);
        for (int s = 0; s < stageCount; s++)
            free(stages[s].program);
        free(program);
        return;
    }
    NpuGraph *entry = npuGraphFor(program, key);
    free(program);

    double start = npuNow();
    if (size)
    {
        // a result written over an input (`npuRun(x, (x) => ..., [x, ...])`) is kept aside until every part has read it
        char *kept[NPU_MAX_RESULTS] = {NULL};
        for (int r = 0; r < entry->results; r++)
        {
            int64_t resultBytes = (int64_t)(entry->outputBytes[r] / size) * batch;
            int over = 0;
            for (int i = 0; i < entry->inputs; i++)
                over |= npuOverlap((const char *)results[r]->data, resultBytes,
                                   (const char *)npuCall.arrays[entry->sources[i]]->data,
                                   batched[entry->sources[i]] ? (int64_t)(entry->sourceBytes[i] / size) * batch
                                                              : (int64_t)entry->sourceBytes[i]);
            if (over && !(kept[r] = malloc((size_t)resultBytes)))
                npuStop("out of memory", 0);
        }

        int runs = 0;
        for (int64_t from = 0; from < batch; from += size, runs++)
        {
            // the last part is as big as the others: it starts where it ends with the batch
            int64_t first = from + size > batch ? batch - size : from;
            for (int i = 0; i < entry->inputs; i++)
            {
                int source = entry->sources[i];
                if (batched[source] || runs == 0)
                    npuCopyIn(entry, i,
                              (const char *)npuCall.arrays[source]->data +
                                  (batched[source] ? entry->sourceBytes[i] / (size_t)size * (size_t)first : 0));
            }
            NPU(npu.zeCommandQueueExecuteCommandLists(npu.queue, 1, &entry->list, NULL), "running the graph");
            NPU(npu.zeCommandQueueSynchronize(npu.queue, UINT64_MAX), "running the graph");
            for (int r = 0; r < entry->results; r++)
                memcpy((kept[r] ? kept[r] : (char *)results[r]->data) +
                           entry->outputBytes[r] / (size_t)size * (size_t)first,
                       entry->buffers[entry->inputs + r], entry->outputBytes[r]);
        }

        for (int r = 0; r < entry->results; r++)
            if (kept[r])
            {
                memcpy(results[r]->data, kept[r], entry->outputBytes[r] / (size_t)size * (size_t)batch);
                free(kept[r]);
            }
        if (npuVerbose())
            fprintf(stderr, "tslang npu: %s ran in %.3f ms, %d parts of a batch of %lld\n", key, npuNow() - start, runs,
                    (long long)batch);
        return;
    }

    npuKeepCall(entry, elementsOf);
    npuRunGraph(entry, results);
}

// npuRun(result, arrow, [x, ...dims], ...) (MLIRGenImpl::mlirGenNpuRun): begin with the arrow's program, then each
// input (an f16[] and its 1 to 5 dimensions, which the front end has checked against its length), then end
TSLANG_NPU_EXPORT void __tslang_npu_run_begin(const char *program)
{
    npuEnter();
    npuCall.program = program;
    npuCall.inputs = 0;
    npuCall.outputs = 0;
    npuCall.owned = 0;
    npuCall.windows = 0;
}

static void npuGroupFlush(void);
static NPU_THREAD_LOCAL int npuGroupCount;

// the calls a group keeps, run before the call being made (whose npuCall they would use: kept aside meanwhile; its
// arrays' pointers into npuCall stay right, as it is put back where it was)
static void npuGroupFlushBefore(void)
{
    if (npuGroupCount == 0)
        return;
    void *kept = malloc(sizeof(npuCall));
    if (!kept)
        npuStop("out of memory", 0);
    memcpy(kept, &npuCall, sizeof(npuCall));
    npuGroupFlush();
    memcpy(&npuCall, kept, sizeof(npuCall));
    free(kept);
}

// an input of n elements the runtime makes, freed after the call
static TsArray *npuOwnedInput(int32_t n)
{
    if (npuCall.inputs >= NPU_MAX_INPUTS)
        npuStop("a graph takes 32 inputs at most", 0);
    TsArray *array = &npuCall.ownedArrays[npuCall.owned++];
    array->data = malloc((size_t)(n > 0 ? n : 1) * 2);
    if (!array->data)
        npuStop("out of memory", 0);
    array->length = n;
    array->capacity = n;
    int i = npuCall.inputs++;
    npuCall.arrays[i] = array;
    npuCall.ranks[i] = 1;
    npuCall.dims[i][0] = n;
    for (int d = 1; d < NPU_MAX_RANK; d++)
        npuCall.dims[i][d] = 1;
    return array;
}

static void npuWindowSource(const TsArray *x)
{
    npuCall.windowData[npuCall.windows] = x->data;
    npuCall.windowBytes[npuCall.windows++] = x->length * 2;
}

// npuLaunch's kernel reading x[i + offset] (MLIRGenImpl::mlirGenNpuLaunch): the elements offset to offset + n of x,
// 0 where that is outside x (a read the kernel guards; past x's end it would be a fault)
TSLANG_NPU_EXPORT void __tslang_npu_run_window(TsArray *x, int32_t offset, int32_t n)
{
    // the calls of its group before it run first: the window is a copy of x as they leave it
    npuGroupFlushBefore();
    TsArray *window = npuOwnedInput(n);
    uint16_t *to = window->data;
    const uint16_t *from = x->data;
    for (int64_t k = 0; k < n; k++)
    {
        int64_t j = (int64_t)offset + k;
        to[k] = j >= 0 && j < x->length ? from[j] : 0;
    }
    npuWindowSource(x);
}

// an f16's value (an index array's element, __tslang_npu_run_gather)
static double npuHalfValue(uint16_t half)
{
    int exponent = (half >> 10) & 0x1F;
    int mantissa = half & 0x3FF;
    double value = exponent == 0    ? ldexp((double)mantissa, -24)
                   : exponent == 31 ? (mantissa ? NAN : INFINITY)
                                    : ldexp((double)(mantissa | 0x400), exponent - 25);
    return half & 0x8000 ? -value : value;
}

// npuLaunch's kernel reading x[scale * i + offset] (stride) or x[scale * idx[i] + offset] (gather, idx an array of
// the kernel, an f16[]'s scale 1 and offset 0): the n elements read, the index truncated as the CPU's element access does (x[1.5] is x[1]), 0 where
// it is outside x (a read the kernel guards; past x's end it would be a fault) or no number
// (an index array's elements: 0 f16, 1 int32, 2 double - an f16[], an int[] or a number[])
static void npuGatherInto(TsArray *x, const TsArray *index, int kind, double scale, double offset, int32_t n)
{
    // the calls of its group before it run first: the copy is of x (and idx) as they leave them
    npuGroupFlushBefore();
    TsArray *gathered = npuOwnedInput(n);
    uint16_t *to = gathered->data;
    const uint16_t *from = x->data;
    for (int64_t k = 0; k < n; k++)
    {
        double v = !index      ? (double)k
                   : kind == 1 ? (double)((const int32_t *)index->data)[k]
                   : kind == 2 ? ((const double *)index->data)[k]
                               : npuHalfValue(((const uint16_t *)index->data)[k]);
        double j = trunc(v * scale + offset);
        to[k] = j >= 0 && j < (double)x->length ? from[(int64_t)j] : 0;
    }
    npuWindowSource(x);
    if (index)
    {
        npuCall.windowData[npuCall.windows] = index->data;
        npuCall.windowBytes[npuCall.windows++] = index->length * (kind == 1 ? 4 : kind == 2 ? 8 : 2);
    }
}

TSLANG_NPU_EXPORT void __tslang_npu_run_stride(TsArray *x, double scale, double offset, int32_t n)
{
    npuGatherInto(x, NULL, 0, scale, offset, n);
}

TSLANG_NPU_EXPORT void __tslang_npu_run_gather(TsArray *x, TsArray *index, double scale, double offset, int32_t n)
{
    npuGatherInto(x, index, 0, scale, offset, n);
}

// x[scale * idx[i] + offset], idx an int[] or a number[]: every index exact, past f16's 2048
TSLANG_NPU_EXPORT void __tslang_npu_run_gather_int(TsArray *x, TsArray *index, double scale, double offset, int32_t n)
{
    npuGatherInto(x, index, 1, scale, offset, n);
}

TSLANG_NPU_EXPORT void __tslang_npu_run_gather_number(TsArray *x, TsArray *index, double scale, double offset,
                                                      int32_t n)
{
    npuGatherInto(x, index, 2, scale, offset, n);
}

// the f16 nearest to a double, ties to even, rounded once (as the CPU's conversion of an int or a number is)
static uint16_t npuHalfOfDouble(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, 8);
    uint16_t sign = (uint16_t)((bits >> 48) & 0x8000);
    int exponent = (int)((bits >> 52) & 0x7ff);
    uint64_t mantissa = bits & 0xfffffffffffffULL;
    if (exponent == 0x7ff)
        return (uint16_t)(sign | 0x7c00 | (mantissa ? 0x200 : 0));
    int e = exponent - 1023 + 15;
    if (e >= 0x1f)
        return (uint16_t)(sign | 0x7c00);
    int shift = 42;
    if (e <= 0)
    {
        // a subnormal f16 (or 0)
        if (e < -10)
            return sign;
        mantissa |= 1ULL << 52;
        shift += 1 - e;
        e = 0;
    }
    uint64_t rest = mantissa & ((1ULL << shift) - 1), half = 1ULL << (shift - 1);
    uint16_t to = (uint16_t)(((uint32_t)e << 10) + (uint32_t)(mantissa >> shift));
    if (rest > half || (rest == half && (to & 1)))
        to++; // (into the next exponent, or Infinity, as it should)
    return (uint16_t)(sign | to);
}

// npuLaunch's kernel using a value made of its index and numbers only (i / n, i % w), and an element of x at an index
// so made (x[i * i]): the program computes each on the CPU, in the kernel's own types, and gives them here one by
// one, between this call's begin and the graph's run. (A thread has the runtime to itself from __tslang_npu_run_begin
// on.)
static uint16_t *npuValuesTo;
static const TsArray *npuElementsFrom;

TSLANG_NPU_EXPORT void __tslang_npu_run_values(int32_t n)
{
    npuValuesTo = npuOwnedInput(n)->data;
}

TSLANG_NPU_EXPORT void __tslang_npu_run_value(int32_t k, double value)
{
    npuValuesTo[k] = npuHalfOfDouble(value);
}

TSLANG_NPU_EXPORT void __tslang_npu_run_elements(TsArray *x, int32_t n)
{
    // the calls of its group before it run first: the copy is of x as they leave it
    npuGroupFlushBefore();
    npuValuesTo = npuOwnedInput(n)->data;
    npuElementsFrom = x;
    npuWindowSource(x);
}

// the index truncated, and 0 outside x, as npuGatherInto
TSLANG_NPU_EXPORT void __tslang_npu_run_element(int32_t k, double index)
{
    double j = trunc(index);
    npuValuesTo[k] = j >= 0 && j < (double)npuElementsFrom->length
                         ? ((const uint16_t *)npuElementsFrom->data)[(int64_t)j]
                         : 0;
}

// npuLaunch's kernel comparing its index with a bound: 1 where `i op bound` holds, 0 where not (op: 0 >, 1 >=, 2 <,
// 3 <=, 4 ==, 5 !=), exact for any n, which the index as an f16 would not be past 2048
TSLANG_NPU_EXPORT void __tslang_npu_run_mask(int32_t op, double bound, int32_t n)
{
    TsArray *mask = npuOwnedInput(n);
    uint16_t *to = mask->data;
    for (int64_t i = 0; i < n; i++)
    {
        double x = (double)i;
        int holds = op == 0 ? x > bound : op == 1 ? x >= bound : op == 2 ? x < bound : op == 3 ? x <= bound
                  : op == 4 ? x == bound : x != bound;
        to[i] = holds ? 0x3C00 : 0; // f16 1 and 0
    }
}

// npuLaunch's kernel comparing an index array's element (an int[]'s or number[]'s, never a value on the NPU) with a
// bound: 1 where `idx[i] op bound` holds, 0 where not (op as __tslang_npu_run_mask's), exact
static void npuIndexMask(const TsArray *index, int kind, int32_t op, double bound, int32_t n)
{
    TsArray *mask = npuOwnedInput(n);
    uint16_t *to = mask->data;
    for (int64_t i = 0; i < n; i++)
    {
        double x = kind == 1 ? (double)((const int32_t *)index->data)[i] : ((const double *)index->data)[i];
        int holds = op == 0 ? x > bound : op == 1 ? x >= bound : op == 2 ? x < bound : op == 3 ? x <= bound
                  : op == 4 ? x == bound : x != bound;
        to[i] = holds ? 0x3C00 : 0; // f16 1 and 0
    }
}

TSLANG_NPU_EXPORT void __tslang_npu_run_mask_int(TsArray *index, int32_t op, double bound, int32_t n)
{
    npuIndexMask(index, 1, op, bound, n);
}

TSLANG_NPU_EXPORT void __tslang_npu_run_mask_number(TsArray *index, int32_t op, double bound, int32_t n)
{
    npuIndexMask(index, 2, op, bound, n);
}

TSLANG_NPU_EXPORT void __tslang_npu_run_input(TsArray *array, int32_t rank, int32_t d0, int32_t d1, int32_t d2,
                                              int32_t d3, int32_t d4)
{
    if (npuCall.inputs >= NPU_MAX_INPUTS)
        npuStop("a graph takes 32 inputs at most", 0);
    int i = npuCall.inputs++;
    npuCall.arrays[i] = array;
    npuCall.ranks[i] = rank;
    int64_t dims[NPU_MAX_RANK] = {d0, d1, d2, d3, d4};
    memcpy(npuCall.dims[i], dims, sizeof(dims));
}

// a number as an input (npuLaunch's kernel's): an f16 of one element, sizes 1, kept by the call itself
TSLANG_NPU_EXPORT void __tslang_npu_run_number(double value)
{
    if (npuCall.inputs >= NPU_MAX_INPUTS)
        npuStop("a graph takes 32 inputs at most", 0);
    int i = npuCall.inputs++;
    npuCall.numbers[i] = npuHalf((float)value);
    npuCall.numberArrays[i].data = &npuCall.numbers[i];
    npuCall.numberArrays[i].length = 1;
    npuCall.numberArrays[i].capacity = 1;
    npuCall.arrays[i] = &npuCall.numberArrays[i];
    npuCall.ranks[i] = 1;
    for (int d = 0; d < NPU_MAX_RANK; d++)
        npuCall.dims[i][d] = 1;
}

// a result's array after the first, in order (npuRun([r0, r1, ...], ...))
TSLANG_NPU_EXPORT void __tslang_npu_run_output(TsArray *array)
{
    if (npuCall.outputs >= NPU_MAX_RESULTS - 1)
        npuStop("npuRun gives 8 results at most", 0);
    npuCall.others[npuCall.outputs++] = array;
}

// ---- a group: NPU calls written one after another (MLIRGenImpl's npu groups), made one graph
//
// Between __tslang_npu_group_begin and _end each call is kept, not run; at the end they are one program: each call's,
// one after the other, its results named (s<k> x) and its inputs that an earlier call of the group gave - the same
// elements, as many - that result (g<k>, reshaped if its sizes differ), not the array; then every array a call wrote
// (the last call's value of it) a result of the graph. Nothing a later call reads may come from the CPU in between:
// the compiler groups only calls whose arguments are names and numbers. When the calls cannot be one graph (an array
// partly another's, more than 8 inputs or results, too many operations) or TSLANG_NPU_GROUP=0, each runs in turn.

#define NPU_GROUP_CALLS 16

typedef struct
{
    const char *program;
    const char *what;
    int inputs;
    TsArray arrays[NPU_MAX_INPUTS]; // the arrays' headers when called (a Float16Array's view is the call's own)
    int ranks[NPU_MAX_INPUTS];
    int64_t dims[NPU_MAX_INPUTS][NPU_MAX_RANK];
    int results;                    // 1 + the outputs
    TsArray resultArrays[NPU_MAX_RESULTS];
    int isNumber[NPU_MAX_INPUTS];   // an input that is a number: its value kept here (the call's, not an array's)
    uint16_t numbers[NPU_MAX_INPUTS];
} NpuGroupCall;

TSLANG_NPU_EXPORT void __tslang_npu_group_flush(void);

static NPU_THREAD_LOCAL int npuGroupDepth;
static NPU_THREAD_LOCAL char npuGroupWhy[200]; // why a group ran its calls one at a time
static NPU_THREAD_LOCAL NpuGroupCall *npuGroupCalls;

static void npuRunRecorded(const NpuGroupCall *call)
{
    npuCall.program = call->program;
    npuCall.inputs = call->inputs;
    for (int i = 0; i < call->inputs; i++)
    {
        npuCall.arrays[i] = (TsArray *)&call->arrays[i];
        npuCall.ranks[i] = call->ranks[i];
        memcpy(npuCall.dims[i], call->dims[i], sizeof(call->dims[i]));
    }
    npuCall.outputs = call->results - 1;
    for (int r = 1; r < call->results; r++)
        npuCall.others[r - 1] = (TsArray *)&call->resultArrays[r];
    npuRunCall((TsArray *)&call->resultArrays[0], call->what);
}

typedef struct
{
    const char *data; // its elements
    int64_t bytes;
    int rank;
    int64_t dims[NPU_NODE_RANK];
    int name;         // s<name>
    int array;        // the result array it is written to at the end (index into the graph's results), -1 none yet
} NpuGroupValue;

static int npuOverlap(const char *a, int64_t aBytes, const char *b, int64_t bBytes)
{
    return a < b + bBytes && b < a + aBytes;
}

static void npuTextAppend(char **text, size_t *size, size_t *length, const char *token)
{
    size_t add = strlen(token) + 1;
    if (*length + add + 1 > *size)
    {
        *size = (*length + add + 1) * 2;
        *text = realloc(*text, *size);
        if (!*text)
            npuStop("out of memory", 0);
    }
    if (*length)
        (*text)[(*length)++] = ' ';
    memcpy(*text + *length, token, add - 1);
    *length += add - 1;
    (*text)[*length] = 0;
}

// What npuGroupRun worked out for a group, kept for the next that is the same: the same programs and sizes, and arrays
// that are one another's in the same way. A group's program depends on the arrays only by which of them are the same
// memory and which lie over a part of another, so that is kept, for each two, and not where they are.
#define NPU_GROUP_PLANS 16
#define NPU_GROUP_PLAN_ARRAYS 96 // (a group of more is worked out each time)

typedef struct
{
    char *text;                        // the merged program; NULL: no plan
    uint64_t lastUse;
    int calls;
    char *programs[NPU_GROUP_CALLS];
    int inputs[NPU_GROUP_CALLS], results[NPU_GROUP_CALLS];
    int ranks[NPU_GROUP_CALLS][NPU_MAX_INPUTS];
    int64_t dims[NPU_GROUP_CALLS][NPU_MAX_INPUTS][NPU_MAX_RANK];
    int arrays;                        // every input and result, call after call
    int64_t bytes[NPU_GROUP_PLAN_ARRAYS];
    uint8_t relation[NPU_GROUP_PLAN_ARRAYS][NPU_GROUP_PLAN_ARRAYS]; // [b][a] of an earlier a: npuRelation
    int graphInputs, graphResults;
    int inputFrom[NPU_MAX_INPUTS];     // the graph's inputs and results: call * 64 + which of its
    int resultFrom[NPU_MAX_RESULTS];
} NpuGroupPlan;

static NpuGroupPlan npuGroupPlans[NPU_GROUP_PLANS];

static uint8_t npuRelation(const char *a, int64_t aBytes, const char *b, int64_t bBytes)
{
    return (uint8_t)((a == b ? 1 : 0) | (npuOverlap(a, aBytes, b, bBytes) ? 2 : 0));
}

// the group's arrays' memory in the plan's order; 0 when they are more than a plan has
static int npuGroupArrays(const char **data)
{
    int count = 0;
    for (int c = 0; c < npuGroupCount; c++)
    {
        const NpuGroupCall *call = &npuGroupCalls[c];
        if (count + call->inputs + call->results > NPU_GROUP_PLAN_ARRAYS)
            return 0;
        for (int i = 0; i < call->inputs; i++)
            data[count++] = (const char *)call->arrays[i].data;
        for (int r = 0; r < call->results; r++)
            data[count++] = (const char *)call->resultArrays[r].data;
    }
    return count;
}

static int npuGroupIsPlan(const NpuGroupPlan *plan, const char *const *data, int arrays)
{
    if (!plan->text || plan->calls != npuGroupCount || plan->arrays != arrays)
        return 0;
    for (int c = 0; c < plan->calls; c++)
    {
        const NpuGroupCall *call = &npuGroupCalls[c];
        if (plan->inputs[c] != call->inputs || plan->results[c] != call->results)
            return 0;
        for (int i = 0; i < call->inputs; i++)
        {
            if (plan->ranks[c][i] != call->ranks[i])
                return 0;
            for (int d = 0; d < call->ranks[i]; d++)
                if (plan->dims[c][i][d] != call->dims[i][d])
                    return 0;
        }
        if (strcmp(plan->programs[c], call->program) != 0)
            return 0;
    }
    for (int b = 1; b < arrays; b++)
        for (int a = 0; a < b; a++)
            if (plan->relation[b][a] != npuRelation(data[a], plan->bytes[a], data[b], plan->bytes[b]))
                return 0;
    return 1;
}

// the group run as its plan says; 0 when there is none
static int npuGroupRunPlanned(void)
{
    const char *data[NPU_GROUP_PLAN_ARRAYS];
    int arrays = npuGroupArrays(data);
    NpuGroupPlan *plan = NULL;
    for (int p = 0; arrays && p < NPU_GROUP_PLANS && !plan; p++)
        if (npuGroupIsPlan(&npuGroupPlans[p], data, arrays))
            plan = &npuGroupPlans[p];
    if (!plan)
        return 0;

    plan->lastUse = ++npuUses;
    if (npuVerbose())
        fprintf(stderr, "tslang npu: a group of %d calls, as before: '%s'\n", npuGroupCount, plan->text);
    npuCall.program = plan->text;
    npuCall.inputs = plan->graphInputs;
    for (int i = 0; i < plan->graphInputs; i++)
    {
        NpuGroupCall *call = &npuGroupCalls[plan->inputFrom[i] / 64];
        int from = plan->inputFrom[i] % 64;
        npuCall.arrays[i] = &call->arrays[from];
        npuCall.ranks[i] = call->ranks[from];
        memcpy(npuCall.dims[i], call->dims[from], sizeof(npuCall.dims[i]));
    }
    TsArray *results[NPU_MAX_RESULTS];
    for (int r = 0; r < plan->graphResults; r++)
        results[r] = &npuGroupCalls[plan->resultFrom[r] / 64].resultArrays[plan->resultFrom[r] % 64];
    npuCall.outputs = plan->graphResults - 1;
    for (int r = 1; r < plan->graphResults; r++)
        npuCall.others[r - 1] = results[r];
    npuRunCall(results[0], "a group of NPU calls");
    return 1;
}

// the group's plan kept: its merged program, its arrays' bytes (the inputs' and the results') and where the graph's
// inputs and results come from
static void npuGroupKeepPlan(const char *text, const int64_t *bytes, int graphInputs, const int *inputFrom,
                             int graphResults, const int *resultFrom)
{
    const char *data[NPU_GROUP_PLAN_ARRAYS];
    int arrays = npuGroupArrays(data);
    if (!arrays)
        return;
    NpuGroupPlan *plan = &npuGroupPlans[0];
    for (int p = 1; p < NPU_GROUP_PLANS && plan->text; p++)
        if (!npuGroupPlans[p].text || npuGroupPlans[p].lastUse < plan->lastUse)
            plan = &npuGroupPlans[p];
    free(plan->text);
    for (int c = 0; c < plan->calls; c++)
        free(plan->programs[c]);
    memset(plan, 0, sizeof(*plan));

    plan->text = malloc(strlen(text) + 1);
    if (!plan->text)
        npuStop("out of memory", 0);
    strcpy(plan->text, text);
    plan->lastUse = ++npuUses;
    plan->calls = npuGroupCount;
    for (int c = 0; c < npuGroupCount; c++)
    {
        const NpuGroupCall *call = &npuGroupCalls[c];
        plan->programs[c] = malloc(strlen(call->program) + 1);
        if (!plan->programs[c])
            npuStop("out of memory", 0);
        strcpy(plan->programs[c], call->program);
        plan->inputs[c] = call->inputs;
        plan->results[c] = call->results;
        memcpy(plan->ranks[c], call->ranks, sizeof(call->ranks));
        memcpy(plan->dims[c], call->dims, sizeof(call->dims));
    }
    plan->arrays = arrays;
    memcpy(plan->bytes, bytes, sizeof(int64_t) * (size_t)arrays);
    for (int b = 1; b < arrays; b++)
        for (int a = 0; a < b; a++)
            plan->relation[b][a] = npuRelation(data[a], bytes[a], data[b], bytes[b]);
    plan->graphInputs = graphInputs;
    plan->graphResults = graphResults;
    memcpy(plan->inputFrom, inputFrom, sizeof(int) * (size_t)graphInputs);
    memcpy(plan->resultFrom, resultFrom, sizeof(int) * (size_t)graphResults);
}

// the group's calls as one program, run; 0 when they cannot be one graph (nothing run then)
static int npuGroupRun(void)
{
    if (npuGroupRunPlanned())
        return 1;

    int64_t arrayBytes[NPU_GROUP_CALLS * (NPU_MAX_INPUTS + NPU_MAX_RESULTS)]; // (the plan's, npuGroupKeepPlan)
    int arrayCount = 0;
    int inputFrom[NPU_MAX_INPUTS];
    NpuGroupValue values[NPU_GROUP_CALLS * NPU_MAX_RESULTS];
    int valueCount = 0;
    TsArray inputs[NPU_MAX_INPUTS];
    int inputRanks[NPU_MAX_INPUTS];
    int64_t inputDims[NPU_MAX_INPUTS][NPU_MAX_RANK];
    int inputCount = 0;
    char *text = NULL;
    size_t size = 0, length = 0;
    int nameBase = 0;
    NpuProgram *parsed = malloc(sizeof(NpuProgram));
    if (!parsed)
        npuStop("out of memory", 0);
    npuGroupWhy[0] = 0;

    for (int c = 0; c < npuGroupCount; c++)
    {
        const NpuGroupCall *call = &npuGroupCalls[c];
        // the call alone: its results' shapes, and its errors as a call of its own
        int ranks[NPU_MAX_INPUTS];
        for (int i = 0; i < call->inputs; i++)
            ranks[i] = call->ranks[i];
        if (!npuParseProgram(parsed, call->program, call->inputs, ranks, (const int64_t(*)[NPU_MAX_RANK])call->dims))
        {
            fprintf(stderr, "tslang npu: %s: %s (program '%s')\n", call->what, parsed->error, call->program);
            exit(1);
        }
        int nothing = 0;
        for (int i = 0; i < parsed->inputs; i++)
            nothing |= npuElements(&parsed->nodes[i]) == 0;
        for (int i = 0; i < parsed->results; i++)
            nothing |= npuElements(&parsed->nodes[parsed->resultNodes[i]]) == 0;
        if (nothing)
        {
            snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "a call of no elements");
            goto separately;
        }
        if (parsed->results != call->results)
        {
            snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "a call leaves other results than its arrays");
            goto separately;
        }

        for (int i = 0; i < parsed->inputs; i++)
            arrayBytes[arrayCount++] = npuElements(&parsed->nodes[i]) * 2;
        for (int i = 0; i < parsed->results; i++)
            arrayBytes[arrayCount++] = npuElementsOf(&parsed->nodes[parsed->resultNodes[i]]) * 2;

        int names = 0; // the s<k>s this call's program uses
        const char *at = call->program;
        while (*at)
        {
            while (*at == ' ')
                at++;
            if (!*at)
                break;
            char token[64];
            int n = 0;
            while (at[n] && at[n] != ' ' && n < 63)
            {
                token[n] = at[n];
                n++;
            }
            token[n] = 0;
            at += n;
            if (*at && *at != ' ')
            {
                snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "a call's operation is too long to merge");
                goto separately;
            }
            char made[96];
            if (token[0] == 'p' && token[1] >= '0' && token[1] <= '9')
            {
                int i = atoi(token + 1);
                const TsArray *array = &call->arrays[i];
                int64_t bytes = 2;
                for (int d = 0; d < call->ranks[i]; d++)
                    bytes *= call->dims[i][d];
                // an earlier call's result: the same elements, as many
                int found = -1;
                for (int v = valueCount - 1; v >= 0 && found < 0; v--)
                {
                    if (values[v].data == (const char *)array->data && values[v].bytes == bytes)
                        found = v;
                    else if (npuOverlap(values[v].data, values[v].bytes, array->data, bytes))
                    {
                        snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "an input is part of an earlier result");
                        goto separately;
                    }
                }
                if (found >= 0)
                {
                    snprintf(made, sizeof(made), "g%d", values[found].name);
                    npuTextAppend(&text, &size, &length, made);
                    int same = values[found].rank == call->ranks[i];
                    for (int d = 0; same && d < call->ranks[i]; d++)
                        same = values[found].dims[d] == call->dims[i][d];
                    if (!same)
                    {
                        int w = snprintf(made, sizeof(made), "reshape");
                        for (int d = 0; d < call->ranks[i]; d++)
                            w += snprintf(made + w, sizeof(made) - w, d ? ",%lld" : "%lld", (long long)call->dims[i][d]);
                        npuTextAppend(&text, &size, &length, made);
                    }
                    continue;
                }

                // a graph input: the same array with the same sizes once
                int input = -1;
                for (int k = 0; k < inputCount && input < 0; k++)
                {
                    int same = inputs[k].data == array->data && inputRanks[k] == call->ranks[i];
                    for (int d = 0; same && d < call->ranks[i]; d++)
                        same = inputDims[k][d] == call->dims[i][d];
                    if (same)
                        input = k;
                }
                if (input < 0)
                {
                    if (inputCount == NPU_MAX_INPUTS)
                    {
                        snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "more than 32 inputs");
                        goto separately;
                    }
                    input = inputCount++;
                    inputFrom[input] = c * 64 + i;
                    inputs[input] = *array;
                    inputRanks[input] = call->ranks[i];
                    memcpy(inputDims[input], call->dims[i], sizeof(call->dims[i]));
                }
                snprintf(made, sizeof(made), "p%d", input);
                npuTextAppend(&text, &size, &length, made);
                continue;
            }

            if ((token[0] == 's' || token[0] == 'g') && token[1] >= '0' && token[1] <= '9')
            {
                int k = atoi(token + 1);
                if (k + 1 > names)
                    names = k + 1;
                snprintf(made, sizeof(made), "%c%d", token[0], nameBase + k);
                npuTextAppend(&text, &size, &length, made);
                continue;
            }

            npuTextAppend(&text, &size, &length, token);
        }
        nameBase += names;

        // its results, from the last (on top) to the first: named, and the values the arrays hold now
        for (int r = call->results - 1; r >= 0; r--)
        {
            const NpuNode *node = &parsed->nodes[parsed->resultNodes[r]];
            const TsArray *array = &call->resultArrays[r];
            int64_t bytes = npuElementsOf(node) * 2;
            char made[32];
            snprintf(made, sizeof(made), "s%d", nameBase);
            npuTextAppend(&text, &size, &length, "num");
            npuTextAppend(&text, &size, &length, made);
            npuTextAppend(&text, &size, &length, "x");
            // an array written again: its value is the new one; partly another's: separately
            for (int v = 0; v < valueCount; v++)
            {
                if (values[v].data == (const char *)array->data && values[v].bytes == bytes)
                {
                    values[v] = values[--valueCount];
                    v--;
                }
                else if (npuOverlap(values[v].data, values[v].bytes, array->data, bytes))
                {
                    snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "a result is part of an earlier one");
                    goto separately;
                }
            }
            NpuGroupValue *value = &values[valueCount++];
            value->data = array->data;
            value->bytes = bytes;
            value->rank = node->rank;
            memcpy(value->dims, node->dims, sizeof(value->dims));
            value->name = nameBase++;
            value->array = c * NPU_MAX_RESULTS + r;
        }
    }

    // the graph's results: each array's last value, in the order written
    if (valueCount > NPU_MAX_RESULTS)
    {
        snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "more than 8 results");
        goto separately;
    }
    {
        // the values in the order their calls wrote them
        for (int a = 1; a < valueCount; a++)
            for (int b = a; b > 0 && values[b - 1].array > values[b].array; b--)
            {
                NpuGroupValue swap = values[b - 1];
                values[b - 1] = values[b];
                values[b] = swap;
            }
        char made[32];
        for (int v = 0; v < valueCount; v++)
        {
            snprintf(made, sizeof(made), "g%d", values[v].name);
            npuTextAppend(&text, &size, &length, made);
        }

        // the program as a whole: its operations within the graph's limits
        int ranks[NPU_MAX_INPUTS];
        for (int i = 0; i < inputCount; i++)
            ranks[i] = inputRanks[i];
        // (npuRunCall's key: the program and the sizes, 2048 characters)
        if (length > 1500)
        {
            snprintf(npuGroupWhy, sizeof(npuGroupWhy), "%s", "the merged program is too long");
            goto separately;
        }
        if (npuVerbose())
            fprintf(stderr, "tslang npu: a group of %d calls: '%s'\n", npuGroupCount, text);
        if (!npuParseProgram(parsed, text, inputCount, ranks, (const int64_t(*)[NPU_MAX_RANK])inputDims))
        {
            snprintf(npuGroupWhy, sizeof(npuGroupWhy), "the merged program: %s", parsed->error);
            goto separately;
        }
        free(parsed);

        TsArray results[NPU_MAX_RESULTS];
        int resultFrom[NPU_MAX_RESULTS];
        for (int v = 0; v < valueCount; v++)
        {
            const NpuGroupCall *call = &npuGroupCalls[values[v].array / NPU_MAX_RESULTS];
            results[v] = call->resultArrays[values[v].array % NPU_MAX_RESULTS];
            resultFrom[v] = values[v].array / NPU_MAX_RESULTS * 64 + values[v].array % NPU_MAX_RESULTS;
        }
        npuGroupKeepPlan(text, arrayBytes, inputCount, inputFrom, valueCount, resultFrom);
        npuCall.program = text;
        npuCall.inputs = inputCount;
        for (int i = 0; i < inputCount; i++)
        {
            npuCall.arrays[i] = &inputs[i];
            npuCall.ranks[i] = inputRanks[i];
            memcpy(npuCall.dims[i], inputDims[i], sizeof(inputDims[i]));
        }
        npuCall.outputs = valueCount - 1;
        for (int v = 1; v < valueCount; v++)
            npuCall.others[v - 1] = &results[v];
        npuRunCall(&results[0], "a group of NPU calls");
        free(text);
        return 1;
    }

separately:
    free(parsed);
    free(text);
    return 0;
}

static void npuGroupFlush(void)
{
    if (npuGroupCount == 0)
        return;
    const char *setting = getenv("TSLANG_NPU_GROUP");
    int merge = npuGroupCount > 1 && !(setting && strcmp(setting, "0") == 0);
    if (!(merge && npuGroupRun()))
    {
        if (npuVerbose() && merge)
            fprintf(stderr, "tslang npu: a group of %d calls runs them one at a time: %s\n", npuGroupCount, npuGroupWhy);
        for (int c = 0; c < npuGroupCount; c++)
            npuRunRecorded(&npuGroupCalls[c]);
    }
    npuGroupCount = 0;
}

// the thread's calls that wait for their group's end, run before an NpuArray is read, written or freed: they were
// written before it. (Not while the thread makes a call: npuGroupFlush would use its npuCall.)
static void npuArrayReady(void)
{
    if (npuGroupCount && npuGroupDepth)
        npuGroupFlush();
    if (npuGroupCount == 0)
        npuViewsDone();
}

// (with room for a row more, zeros: a graph of a line laid out in rows reads its last row whole, npuLineOf)
static void *npuArrayMemory(size_t bytes)
{
    void *data = NULL;
    ze_host_mem_alloc_desc_t hostDesc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, NULL, 0};
    if (npu.zeMemAllocHost(npu.context, &hostDesc, bytes + NPU_ROW * 2, 4096, &data) != 0)
        return NULL;
    memset((char *)data + bytes, 0, NPU_ROW * 2);
    return data;
}

TSLANG_NPU_EXPORT void *__tslang_npu_array_new(const TsArray *from, int64_t length, const NpuCollector *collector)
{
    npuEnter();
    npuNoNpu();
    npuArrayReady();
    if (from)
        length = from->length;
    if (length < 0)
    {
        fprintf(stderr, "tslang npu: npuArray(n) of %lld elements\n", (long long)length);
        exit(1);
    }

    // (the collector runs on the CPU's allocations, and a handle is a few bytes of them: __tslang_gpu_array_new)
    size_t bytes = (size_t)length * 2;
    size_t limit = npuArrayBytesAfterCollect > NPU_ARRAY_COLLECT_MIN ? npuArrayBytesAfterCollect : NPU_ARRAY_COLLECT_MIN;
    if (npuArrayBytesSinceCollect + bytes >= limit)
        npuArrayCollect(collector);
    else
        npuArraySweep();

    NpuArray *array = calloc(1, sizeof(NpuArray));
    NpuArrayHandle *handle = collector->alloc(sizeof(NpuArrayHandle));
    if (!array || !handle)
        npuStop("out of memory", 0);
    array->view.data = npuArrayMemory(bytes);
    if (!array->view.data)
    {
        npuArrayCollect(collector);
        array->view.data = npuArrayMemory(bytes);
    }
    if (!array->view.data)
    {
        fprintf(stderr, "tslang npu: npuArray: no memory for %lld elements\n", (long long)length);
        exit(1);
    }
    if (from)
        memcpy(array->view.data, from->data, bytes);
    else
        memset(array->view.data, 0, bytes);
    array->view.length = array->view.capacity = length;
    array->word = -1;
    array->bytes = bytes;
    npuArrayBytes += bytes;
    npuArrayBytesSinceCollect += bytes;

    handle->magic = NPU_ARRAY_MAGIC;
    handle->array = array;
    array->link = handle;
    if (collector->link)
        collector->link(&array->link, handle);
    array->next = npuArrays;
    npuArrays = array;
    npuLeave();
    return handle;
}

TSLANG_NPU_EXPORT int64_t __tslang_npu_array_length(void *handle)
{
    return npuArrayCheck(handle, "NpuArray.length")->view.length;
}

// the f16[] a call is given for it (within the call: nothing here takes the lock or runs a group)
TSLANG_NPU_EXPORT TsArray *__tslang_npu_array_view(void *handle)
{
    NpuArray *array = npuArrayCheck(handle, "an NPU call");
    npuPin(array, 1);
    if (npuViewCount == npuViewRoom)
    {
        npuViewRoom = npuViewRoom ? npuViewRoom * 2 : 64;
        npuViews = realloc(npuViews, sizeof(NpuArray *) * (size_t)npuViewRoom);
        if (!npuViews)
            npuStop("out of memory", 0);
    }
    npuViews[npuViewCount++] = array;
    return &array->view;
}

static void npuArrayCopy(void *handle, TsArray *host, int toHost)
{
    const char *what = toHost ? "npuRead" : "npuWrite";
    npuEnter();
    npuArrayReady();
    NpuArray *array = npuArrayCheck(handle, what);
    if (!host || host->length != array->view.length)
    {
        fprintf(stderr, "tslang npu: %s copies between an NpuArray of %lld and an array of the same length, not of %lld\n",
                what, (long long)array->view.length, host ? (long long)host->length : 0LL);
        exit(1);
    }
    if (toHost)
        memcpy(host->data, array->view.data, array->bytes);
    else
        memcpy(array->view.data, host->data, array->bytes);
    npuLeave();
}

TSLANG_NPU_EXPORT void __tslang_npu_array_read(void *handle, TsArray *host) { npuArrayCopy(handle, host, 1); }

TSLANG_NPU_EXPORT void __tslang_npu_array_write(void *handle, TsArray *host) { npuArrayCopy(handle, host, 0); }

#define NPU_ARRAY_REST INT64_MAX // npuWrite's count, not given: to the end of the array it copies from

// count elements of host, from its element from on, into the NpuArray from its element at on
TSLANG_NPU_EXPORT void __tslang_npu_array_write_part(void *handle, TsArray *host, int64_t at, int64_t from,
                                                     int64_t count)
{
    npuEnter();
    npuArrayReady();
    NpuArray *array = npuArrayCheck(handle, "npuWrite");
    int64_t length = host ? (int64_t)host->length : 0, room = (int64_t)array->view.length;
    if (count == NPU_ARRAY_REST && from >= 0 && from <= length)
        count = length - from;
    // (no sums: they could overflow)
    if (from < 0 || from > length || count < 0 || count > length - from)
    {
        fprintf(stderr, "tslang npu: npuWrite of %lld elements from element %lld on of an array of %lld\n",
                count == NPU_ARRAY_REST ? 0LL : (long long)count, (long long)from, (long long)length);
        exit(1);
    }
    if (at < 0 || at > room || count > room - at)
    {
        fprintf(stderr, "tslang npu: npuWrite of %lld elements to element %lld on of an NpuArray of %lld\n",
                (long long)count, (long long)at, (long long)room);
        exit(1);
    }
    if (count)
        memcpy((char *)array->view.data + at * 2, (const char *)host->data + from * 2, (size_t)count * 2);
    npuLeave();
}

// the array's memory given back, or left for the next sweep when a call of another thread's still has it
static void npuArrayRelease(NpuArray *array)
{
    if (array->freed)
        return;
    npuArrayReady();
    npuArrayBytesSinceCollect -= array->bytes < npuArrayBytesSinceCollect ? array->bytes : npuArrayBytesSinceCollect;
    array->freed = 1;
    if (array->pins == 0)
        npuArrayDrop(array);
}

TSLANG_NPU_EXPORT void __tslang_npu_array_free(void *handle)
{
    npuEnter();
    npuArrayRelease(npuArrayCheck(handle, "npuFree"));
    npuLeave();
}

// -mm=rc and own: the handle is a counted block, its 32-bit count right in front, one when made (the stubs that make
// one say their result is owned), and its last release comes here (OwnershipRoutineLogic, NpuArrayType)
// CompileOptions::heapBlockHeaderBytes
#define HEAP_BLOCK_HEADER_BYTES 8

TSLANG_NPU_EXPORT void *__tslang_npu_array_counted_alloc(size_t bytes)
{
    char *block = calloc(1, HEAP_BLOCK_HEADER_BYTES + bytes);
    if (!block)
        return NULL;
    ((int32_t *)(block + HEAP_BLOCK_HEADER_BYTES))[-1] = 1;
    return block + HEAP_BLOCK_HEADER_BYTES;
}

TSLANG_NPU_EXPORT void __tslang_npu_array_release(void *given)
{
    NpuArrayHandle *handle = (NpuArrayHandle *)given;
    if (!handle || handle->magic != NPU_ARRAY_MAGIC)
        return;
    npuEnter();
    npuArrayRelease(handle->array);
    handle->array->link = NULL; // the record goes at the next sweep
    npuLeave();
    handle->magic = 0;
    free((char *)handle - HEAP_BLOCK_HEADER_BYTES);
}

// the call npuCall holds: kept for its group's end, or run
static void npuSubmit(TsArray *result, const char *what)
{
    if (npuGroupDepth == 0)
    {
        npuRunCall(result, what);
        npuViewsDone();
        return;
    }

    if (!npuGroupCalls)
    {
        npuGroupCalls = malloc(sizeof(NpuGroupCall) * NPU_GROUP_CALLS);
        if (!npuGroupCalls)
            npuStop("out of memory", 0);
    }
    // (kept first: a full group's run uses npuCall)
    NpuGroupCall kept;
    NpuGroupCall *call = &kept;
    call->program = npuCall.program;
    call->what = what;
    call->inputs = npuCall.inputs;
    for (int i = 0; i < npuCall.inputs; i++)
    {
        call->arrays[i] = *npuCall.arrays[i];
        call->ranks[i] = npuCall.ranks[i];
        memcpy(call->dims[i], npuCall.dims[i], sizeof(npuCall.dims[i]));
        call->isNumber[i] = npuCall.arrays[i] == &npuCall.numberArrays[i];
        call->numbers[i] = npuCall.numbers[i];
    }
    call->results = 1 + npuCall.outputs;
    call->resultArrays[0] = *result;
    for (int r = 0; r < npuCall.outputs; r++)
        call->resultArrays[1 + r] = *npuCall.others[r];
    if (npuGroupCount == NPU_GROUP_CALLS)
        npuGroupFlush();
    NpuGroupCall *placed = &npuGroupCalls[npuGroupCount++];
    *placed = kept;
    for (int i = 0; i < placed->inputs; i++)
        if (placed->isNumber[i])
            placed->arrays[i].data = &placed->numbers[i];
}

// (a group is the statements of one block: never one in another; a check's throw ends it, so the end may come
// twice)
TSLANG_NPU_EXPORT void __tslang_npu_group_begin(void)
{
    __tslang_npu_group_flush();
    npuGroupDepth = 1;
}

TSLANG_NPU_EXPORT void __tslang_npu_group_end(void)
{
    npuGroupDepth = 0;
    __tslang_npu_group_flush();
}

// before a call of the group stops the program or throws (its RangeError): the calls before it run first, as written
TSLANG_NPU_EXPORT void __tslang_npu_group_flush(void)
{
    if (npuGroupCount)
    {
        npuEnter();
        npuGroupFlush();
        npuViewsDone();
        npuLeave();
    }
    else
        npuViewsDone();
}

TSLANG_NPU_EXPORT void __tslang_npu_run_end(TsArray *result)
{
    if (npuCall.owned == 0)
    {
        npuSubmit(result, "npuRun");
        npuLeave();
        return;
    }

    // a call with windows or masks: an array read shifted is none it writes (in parallel each element would read
    // another's old or new value), and it runs now, after its group's calls before it (its inputs are its own)
    for (int w = 0; w < npuCall.windows; w++)
        for (int r = 0; r <= npuCall.outputs; r++)
        {
            const TsArray *written = r == 0 ? result : npuCall.others[r - 1];
            if (npuOverlap(npuCall.windowData[w], npuCall.windowBytes[w], written->data, written->length * 2))
            {
                fprintf(stderr, "tslang npu: npuLaunch: an array the kernel reads at another element than i (x[i "
                                "+ k], x[2 * i], x[idx[i]]), or an index array, is one it writes\n");
                exit(1);
            }
        }

    npuGroupFlushBefore();
    int owned = npuCall.owned;
    npuRunCall(result, "npuLaunch");
    for (int o = 0; o < owned; o++)
        free(npuCall.ownedArrays[o].data);
    npuCall.owned = 0;
    npuViewsDone();
    npuLeave();
}

// npuMatMul(c, a, b, m, n, k, form): c = a.b (form 0), a.b^T (1), a^T.b (2), the arrays' elements f16; the front end
// has checked the sizes (0 or more) and the arrays' lengths
TSLANG_NPU_EXPORT void __tslang_npu_matmul(TsArray *c, TsArray *a, TsArray *b, int32_t m, int32_t n, int32_t k,
                                           int32_t form)
{
    if (m <= 0 || n <= 0)
    {
        if (npuGroupCount == 0)
            npuViewsDone();
        return;
    }
    if (form < 0 || form > 2)
        npuStop("npuMatMul's form is not one it knows", (NpuResult)form);
    if (k <= 0)
    {
        // the empty sum: no graph of a 0-sized dimension (after its group's calls before it)
        __tslang_npu_group_flush();
        memset(c->data, 0, (size_t)m * n * 2);
        return;
    }

    static const char *programs[] = {"p0 p1 mm00", "p0 p1 mm01", "p0 p1 mm10"};
    npuEnter();
    npuCall.program = programs[form];
    npuCall.inputs = 2;
    npuCall.outputs = 0;
    npuCall.arrays[0] = a;
    npuCall.arrays[1] = b;
    npuCall.ranks[0] = npuCall.ranks[1] = 2;
    npuCall.dims[0][0] = form == 2 ? k : m;
    npuCall.dims[0][1] = form == 2 ? m : k;
    npuCall.dims[1][0] = form == 1 ? n : k;
    npuCall.dims[1][1] = form == 1 ? k : n;
    npuSubmit(c, "npuMatMul");
    npuLeave();
}
