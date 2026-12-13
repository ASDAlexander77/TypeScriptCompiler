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
static pthread_mutex_t npuLock = PTHREAD_MUTEX_INITIALIZER;
static void npuEnter(void) { pthread_mutex_lock(&npuLock); }
static void npuLeave(void) { pthread_mutex_unlock(&npuLock); }
static double npuNow(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}
#endif

typedef int NpuResult; // ze_result_t: 0 is success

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

static int npuVerbose(void)
{
    const char *value = getenv("TSLANG_NPU_VERBOSE");
    return value && *value && strcmp(value, "0") != 0;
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

// ---- graphs: one per shape and form, kept for the run

enum
{
    NPU_FORM_NN = 0, // c = a.b
    NPU_FORM_NT = 1, // c = a.b^T
    NPU_FORM_TN = 2, // c = a^T.b
};

typedef struct
{
    int32_t m, n, k, form;
    ze_handle graph, list; // list: the graph's execution, closed, run again for each product
    uint8_t *input;        // what the graph was made from: a graph may keep reading it (an imported blob does)
    void *a, *b, *c;       // host memory the NPU reads and writes, bound to the graph
    uint64_t lastUse;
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

// OpenVINO IR (version 11) of the product: two f16 Parameters, a MatMul (opset1), a Result
static char *npuGraphXml(int32_t m, int32_t n, int32_t k, int32_t form, size_t *size)
{
    int32_t a0 = form == NPU_FORM_TN ? k : m, a1 = form == NPU_FORM_TN ? m : k;
    int32_t b0 = form == NPU_FORM_NT ? n : k, b1 = form == NPU_FORM_NT ? k : n;
    const char *transposeA = form == NPU_FORM_TN ? "true" : "false";
    const char *transposeB = form == NPU_FORM_NT ? "true" : "false";
    char *xml = malloc(4096);
    if (!xml)
        return NULL;
    int length = snprintf(
        xml, 4096,
        "<?xml version=\"1.0\"?>\n"
        "<net name=\"tslang_npu_matmul\" version=\"11\">\n"
        "<layers>\n"
        "<layer id=\"0\" name=\"a\" type=\"Parameter\" version=\"opset1\">"
        "<data shape=\"%d,%d\" element_type=\"f16\"/>"
        "<output><port id=\"0\" precision=\"FP16\" names=\"a\"><dim>%d</dim><dim>%d</dim></port></output></layer>\n"
        "<layer id=\"1\" name=\"b\" type=\"Parameter\" version=\"opset1\">"
        "<data shape=\"%d,%d\" element_type=\"f16\"/>"
        "<output><port id=\"0\" precision=\"FP16\" names=\"b\"><dim>%d</dim><dim>%d</dim></port></output></layer>\n"
        "<layer id=\"2\" name=\"c\" type=\"MatMul\" version=\"opset1\">"
        "<data transpose_a=\"%s\" transpose_b=\"%s\"/>"
        "<input><port id=\"0\" precision=\"FP16\"><dim>%d</dim><dim>%d</dim></port>"
        "<port id=\"1\" precision=\"FP16\"><dim>%d</dim><dim>%d</dim></port></input>"
        "<output><port id=\"2\" precision=\"FP16\" names=\"c\"><dim>%d</dim><dim>%d</dim></port></output></layer>\n"
        "<layer id=\"3\" name=\"c/sink_port_0\" type=\"Result\" version=\"opset1\">"
        "<input><port id=\"0\" precision=\"FP16\"><dim>%d</dim><dim>%d</dim></port></input></layer>\n"
        "</layers>\n"
        "<edges>\n"
        "<edge from-layer=\"0\" from-port=\"0\" to-layer=\"2\" to-port=\"0\"/>\n"
        "<edge from-layer=\"1\" from-port=\"0\" to-layer=\"2\" to-port=\"1\"/>\n"
        "<edge from-layer=\"2\" from-port=\"2\" to-layer=\"3\" to-port=\"0\"/>\n"
        "</edges>\n"
        "<rt_info><is_new_api value=\"true\"/><use_indices_for_io_metadata value=\"true\"/></rt_info>\n"
        "</net>\n",
        a0, a1, a0, a1, b0, b1, b0, b1, transposeA, transposeB, a0, a1, b0, b1, m, n, m, n);
    if (length <= 0 || length >= 4096)
    {
        free(xml);
        return NULL;
    }
    *size = (size_t)length;
    return xml;
}

// the disk cache: <dir>/matmul_<form>_<m>x<n>x<k>_c<compiler>_d<driver>.blob; TSLANG_NPU_CACHE: a directory, or 0
// for none; by default %LOCALAPPDATA%\tslang\npu-cache (Windows), $XDG_CACHE_HOME/tslang/npu-cache or
// ~/.cache/tslang/npu-cache
static int npuCachePath(char *path, size_t size, int32_t m, int32_t n, int32_t k, int32_t form, int create)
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
    static const char *forms[] = {"nn", "nt", "tn"};
    int length = snprintf(path, size, "%s%cmatmul_%s_%dx%dx%d_c%u.%u_d%u.blob", dir, separator, forms[form], m, n, k,
                          npu.properties.compilerVersion.major, npu.properties.compilerVersion.minor,
                          npu.driverVersion);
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

static void npuWriteCache(ze_handle graph, int32_t m, int32_t n, int32_t k, int32_t form)
{
    char path[1200], temporary[1240];
    if (!npuCachePath(path, sizeof(path), m, n, k, form, 1))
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
            int written = fwrite(binary, 1, size, file) == size;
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
static ze_handle npuCreateGraph(int32_t m, int32_t n, int32_t k, int32_t form, uint8_t **input)
{
    ze_handle graph = NULL;
    double start = npuNow();

    // compiled by an earlier run
    char path[1200];
    size_t blobSize = 0;
    uint8_t *blob = npuCachePath(path, sizeof(path), m, n, k, form, 0) ? npuReadFile(path, &blobSize) : NULL;
    if (blob)
    {
        ze_graph_desc_2_t desc = {ZE_STRUCTURE_TYPE_GRAPH_DESC_2, NULL, ZE_GRAPH_FORMAT_NATIVE, blobSize, blob, NULL, 0};
        NpuResult r = npu.graph->pfnCreate2(npu.context, npu.device, &desc, &graph);
        if (r == 0)
        {
            *input = blob;
            if (npuVerbose())
                fprintf(stderr, "tslang npu: %dx%dx%d loaded from %s in %.1f ms\n", m, n, k, path, npuNow() - start);
            return graph;
        }
        // a blob the driver no longer takes: compiled again, and written over
        free(blob);
        graph = NULL;
    }

    // serialized IR (the NPU plugin's VCLSerializerWithWeightsCopy): compiler version, 2 (xml and weights), the xml's
    // size and text, the weights' size and bytes (none)
    size_t xmlSize = 0;
    char *xml = npuGraphXml(m, n, k, form, &xmlSize);
    if (!xml)
        npuStop("the product's graph does not fit its buffer", 0);
    uint32_t count = 2;
    uint64_t xmlSize64 = xmlSize, weightsSize = 0;
    size_t irSize = sizeof(npu.properties.compilerVersion) + sizeof(count) + 8 + xmlSize + 8;
    uint8_t *ir = malloc(irSize), *p = ir;
    if (!ir)
        npuStop("out of memory for the product's graph", 0);
    memcpy(p, &npu.properties.compilerVersion, sizeof(npu.properties.compilerVersion));
    p += sizeof(npu.properties.compilerVersion);
    memcpy(p, &count, sizeof(count));
    p += sizeof(count);
    memcpy(p, &xmlSize64, 8);
    p += 8;
    memcpy(p, xml, xmlSize);
    p += xmlSize;
    memcpy(p, &weightsSize, 8);
    free(xml);

    // inputs and output by index, f16, 2-D ("NC")
    const char *flags = "--inputs_precisions=\"0:FP16 1:FP16\" --inputs_layouts=\"0:NC 1:NC\" "
                        "--outputs_precisions=\"0:FP16\" --outputs_layouts=\"0:NC\" "
                        "--config NPU_PLATFORM=\"AUTO_DETECT\"";
    ze_graph_desc_2_t desc = {ZE_STRUCTURE_TYPE_GRAPH_DESC_2, NULL, ZE_GRAPH_FORMAT_NGRAPH_LITE, irSize, ir, flags, 0};
    NpuResult r = npu.graph->pfnCreate2(npu.context, npu.device, &desc, &graph);
    if (r != 0)
    {
        npuBuildLog(graph);
        npuStop("the NPU's compiler refused the product's graph", r);
    }

    *input = ir;

    if (npuVerbose())
        fprintf(stderr, "tslang npu: %dx%dx%d compiled in %.1f ms\n", m, n, k, npuNow() - start);
    npuWriteCache(graph, m, n, k, form);
    return graph;
}

static void npuDropGraph(NpuGraph *entry)
{
    if (entry->list)
        npu.zeCommandListDestroy(entry->list);
    if (entry->graph)
        npu.graph->pfnDestroy(entry->graph);
    free(entry->input);
    if (entry->a)
        npu.zeMemFree(npu.context, entry->a);
    if (entry->b)
        npu.zeMemFree(npu.context, entry->b);
    if (entry->c)
        npu.zeMemFree(npu.context, entry->c);
    memset(entry, 0, sizeof(*entry));
}

static NpuGraph *npuGraphFor(int32_t m, int32_t n, int32_t k, int32_t form)
{
    NpuGraph *free_ = NULL, *oldest = NULL;
    for (int i = 0; i < NPU_GRAPHS; i++)
    {
        NpuGraph *entry = &npuGraphs[i];
        if (entry->graph && entry->m == m && entry->n == n && entry->k == k && entry->form == form)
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

    entry->graph = npuCreateGraph(m, n, k, form, &entry->input);
    entry->m = m;
    entry->n = n;
    entry->k = k;
    entry->form = form;
    entry->lastUse = ++npuUses;

    ze_graph_properties_t properties = {ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES, NULL, 0};
    NPU(npu.graph->pfnGetProperties(entry->graph, &properties), "pfnGetProperties failed");
    if (properties.numGraphArgs != 3)
        npuStop("the product's graph does not have 3 arguments", (NpuResult)properties.numGraphArgs);

    size_t sizes[3] = {(size_t)m * k * 2, (size_t)k * n * 2, (size_t)m * n * 2};
    void **buffers[3] = {&entry->a, &entry->b, &entry->c};
    for (uint32_t i = 0; i < 3; i++)
    {
        ze_host_mem_alloc_desc_t hostDesc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, NULL, 0};
        NPU(npu.zeMemAllocHost(npu.context, &hostDesc, sizes[i], 4096, buffers[i]), "zeMemAllocHost failed");
        NPU(npu.graph->pfnSetArgumentValue(entry->graph, i, *buffers[i]), "pfnSetArgumentValue failed");
    }

    // initialized once (its weights, none here, and the NPU's own setup), by the call or a command list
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

// npuMatMul(c, a, b, m, n, k, form): c = a.b (form 0), a.b^T (1), a^T.b (2), the arrays' elements f16; the front end
// has checked the sizes (0 or more) and the arrays' lengths
TSLANG_NPU_EXPORT void __tslang_npu_matmul(TsArray *c, TsArray *a, TsArray *b, int32_t m, int32_t n, int32_t k,
                                           int32_t form)
{
    if (m <= 0 || n <= 0)
        return;
    if (form < NPU_FORM_NN || form > NPU_FORM_TN)
        npuStop("npuMatMul's form is not one it knows", (NpuResult)form);
    if (k <= 0)
    {
        // the empty sum: no graph of a 0-sized dimension
        memset(c->data, 0, (size_t)m * n * 2);
        return;
    }

    npuEnter();
    if (!npuInit())
    {
        fprintf(stderr, "tslang npu: npuMatMul has no NPU: %s\n", npu.reason);
        exit(1);
    }

    NpuGraph *entry = npuGraphFor(m, n, k, form);
    double start = npuNow();
    memcpy(entry->a, a->data, (size_t)m * k * 2);
    memcpy(entry->b, b->data, (size_t)k * n * 2);
    NPU(npu.zeCommandQueueExecuteCommandLists(npu.queue, 1, &entry->list, NULL), "running the product");
    NPU(npu.zeCommandQueueSynchronize(npu.queue, UINT64_MAX), "running the product");
    memcpy(c->data, entry->c, (size_t)m * n * 2);
    if (npuVerbose())
        fprintf(stderr, "tslang npu: %dx%dx%d ran in %.3f ms\n", m, n, k, npuNow() - start);
    npuLeave();
}
