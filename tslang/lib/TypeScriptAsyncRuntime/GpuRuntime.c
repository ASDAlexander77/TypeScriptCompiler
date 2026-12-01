// tslang GPU launcher (prototype): runs a kernel the compiler outlined (tslang/gpu.cpp) on an NVIDIA GPU through
// the CUDA driver API (__tslang_cuda_launch, the code is PTX), on an AMD GPU through HIP (__tslang_hip_launch,
// the code is a code object for the GPU's gfx architecture) or on an Intel GPU through Level Zero
// (__tslang_level_zero_launch, the code is SPIR-V with its size ahead of it).
//
// No CUDA toolkit, HIP SDK or oneAPI is needed at build time: the driver library (nvcuda.dll / libcuda.so.1,
// amdhip64_*.dll / libamdhip64.so, or ze_loader.dll / libze_loader.so.1) is loaded on the first launch and the
// few entry points used are looked up by name.
//
// Arguments are passed as one int64 slot each, described by `kinds`:
//   kinds[k] > 0   a tslang array (pointer to its { ptr data, i64 length, i64 capacity } header) whose elements
//                  are kinds[k] bytes: its data is copied to the device, a device header made for it, and the
//                  data copied back after the kernel ran
//   kinds[k] == 0  an i32 scalar
//   kinds[k] == -1 an f64 scalar (its bits)
//   kinds[k] == -2 an i64 scalar
// The kernel itself is `kernelName(i32 n, args...)`, run on n threads (one per index), in blocks of 256.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef int GpuResult; // CUresult / hipError_t: 0 is success
typedef unsigned long long GpuPtr;

// what a launch needs of a driver
typedef struct
{
    const char *name;
    int ready; // 0 = not tried, 1 = ok
    void *(*loadModule)(const void *code, char *log, size_t logSize, GpuResult *result);
    GpuResult (*getFunction)(void **fn, void *module, const char *name);
    GpuResult (*alloc)(GpuPtr *ptr, size_t bytes);
    GpuResult (*free)(GpuPtr ptr);
    GpuResult (*toDevice)(GpuPtr dst, const void *src, size_t bytes);
    GpuResult (*toHost)(void *dst, GpuPtr src, size_t bytes);
    // params[k] points at argument k, which is sizes[k] bytes (CUDA and HIP read the sizes from the kernel)
    GpuResult (*launch)(void *fn, unsigned grid, unsigned block, int count, void **params, const size_t *sizes);
    GpuResult (*synchronize)(void);
    const char *(*errorText)(GpuResult result);
    // one module per code image (the compiler emits each program's code once)
    const void *moduleCode[16];
    void *modules[16];
    int moduleCount;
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

static void *gpuLoadFirst(const char **names, const char *what)
{
    for (int i = 0; names[i]; i++)
    {
        void *lib = gpuLoad(names[i]);
        if (lib)
            return lib;
    }
    fprintf(stderr, "tslang gpu: %s is not installed\n", what);
    exit(1);
}

static void *gpuRequire(void *lib, const char *name)
{
    void *sym = gpuSym(lib, name);
    if (!sym)
    {
        fprintf(stderr, "tslang gpu: the driver has no %s\n", name);
        exit(1);
    }
    return sym;
}

// ---- NVIDIA: the CUDA driver API, the primary context of device 0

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
    void *ctx;
} cu;

static void *cudaLoadModule(const void *code, char *log, size_t logSize, GpuResult *result)
{
    // the driver's JIT log says why PTX does not compile
    int options[] = {5 /*CU_JIT_ERROR_LOG_BUFFER*/, 6 /*CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES*/};
    void *values[] = {log, (void *)(uintptr_t)logSize};
    void *module = NULL;
    *result = cu.cuModuleLoadDataEx(&module, code, 2, options, values);
    return module;
}
static GpuResult cudaGetFunction(void **fn, void *module, const char *name) { return cu.cuModuleGetFunction(fn, module, name); }
static GpuResult cudaAlloc(GpuPtr *ptr, size_t bytes) { return cu.cuMemAlloc(ptr, bytes); }
static GpuResult cudaFree(GpuPtr ptr) { return cu.cuMemFree(ptr); }
static GpuResult cudaToDevice(GpuPtr dst, const void *src, size_t bytes) { return cu.cuMemcpyHtoD(dst, src, bytes); }
static GpuResult cudaToHost(void *dst, GpuPtr src, size_t bytes) { return cu.cuMemcpyDtoH(dst, src, bytes); }
static GpuResult cudaLaunch(void *fn, unsigned grid, unsigned block, int count, void **params, const size_t *sizes)
{
    (void)count;
    (void)sizes;
    return cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
}
static GpuResult cudaSynchronize(void) { return cu.cuCtxSynchronize(); }
static const char *cudaErrorText(GpuResult r)
{
    const char *text = "";
    if (cu.cuGetErrorString)
        cu.cuGetErrorString(r, &text);
    return text;
}

static GpuDriver cudaDriver = {"cuda", 0, cudaLoadModule, cudaGetFunction, cudaAlloc, cudaFree, cudaToDevice,
                               cudaToHost, cudaLaunch, cudaSynchronize, cudaErrorText};

static GpuDriver *cudaInit(void)
{
    if (!cudaDriver.ready)
    {
        void *lib = gpuLoadFirst(cudaLibraries, "the NVIDIA driver (nvcuda)");
        *(void **)&cu.cuInit = gpuRequire(lib, "cuInit");
        *(void **)&cu.cuDeviceGet = gpuRequire(lib, "cuDeviceGet");
        *(void **)&cu.cuDevicePrimaryCtxRetain = gpuRequire(lib, "cuDevicePrimaryCtxRetain");
        *(void **)&cu.cuCtxSetCurrent = gpuRequire(lib, "cuCtxSetCurrent");
        *(void **)&cu.cuModuleLoadDataEx = gpuRequire(lib, "cuModuleLoadDataEx");
        *(void **)&cu.cuModuleGetFunction = gpuRequire(lib, "cuModuleGetFunction");
        *(void **)&cu.cuMemAlloc = gpuRequire(lib, "cuMemAlloc_v2");
        *(void **)&cu.cuMemFree = gpuRequire(lib, "cuMemFree_v2");
        *(void **)&cu.cuMemcpyHtoD = gpuRequire(lib, "cuMemcpyHtoD_v2");
        *(void **)&cu.cuMemcpyDtoH = gpuRequire(lib, "cuMemcpyDtoH_v2");
        *(void **)&cu.cuLaunchKernel = gpuRequire(lib, "cuLaunchKernel");
        *(void **)&cu.cuCtxSynchronize = gpuRequire(lib, "cuCtxSynchronize");
        *(void **)&cu.cuGetErrorString = gpuRequire(lib, "cuGetErrorString");
        int dev;
        GPU(&cudaDriver, cu.cuInit(0), "cuInit");
        GPU(&cudaDriver, cu.cuDeviceGet(&dev, 0), "cuDeviceGet");
        GPU(&cudaDriver, cu.cuDevicePrimaryCtxRetain(&cu.ctx, dev), "cuDevicePrimaryCtxRetain");
        cudaDriver.ready = 1;
    }
    GPU(&cudaDriver, cu.cuCtxSetCurrent(cu.ctx), "cuCtxSetCurrent");
    return &cudaDriver;
}

// ---- AMD: HIP's module API (the driver-API mirror of CUDA's), device 0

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
} hip;

static void *hipLoadModule(const void *code, char *log, size_t logSize, GpuResult *result)
{
    (void)log;
    (void)logSize;
    void *module = NULL;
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
static GpuResult hipLaunch(void *fn, unsigned grid, unsigned block, int count, void **params, const size_t *sizes)
{
    (void)count;
    (void)sizes;
    return hip.hipModuleLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL);
}
static GpuResult hipSynchronize(void) { return hip.hipDeviceSynchronize(); }
static const char *hipErrorText(GpuResult r) { return hip.hipGetErrorString ? hip.hipGetErrorString(r) : ""; }

static GpuDriver hipDriver = {"hip", 0, hipLoadModule, hipGetFunction, hipAlloc, hipFreeBuffer, hipToDevice,
                              hipToHost, hipLaunch, hipSynchronize, hipErrorText};

static GpuDriver *hipInitDriver(void)
{
    if (!hipDriver.ready)
    {
        void *lib = gpuLoadFirst(hipLibraries, "the AMD HIP runtime (amdhip64)");
        *(void **)&hip.hipInit = gpuRequire(lib, "hipInit");
        *(void **)&hip.hipSetDevice = gpuRequire(lib, "hipSetDevice");
        *(void **)&hip.hipModuleLoadData = gpuRequire(lib, "hipModuleLoadData");
        *(void **)&hip.hipModuleGetFunction = gpuRequire(lib, "hipModuleGetFunction");
        *(void **)&hip.hipMalloc = gpuRequire(lib, "hipMalloc");
        *(void **)&hip.hipFree = gpuRequire(lib, "hipFree");
        *(void **)&hip.hipMemcpyHtoD = gpuRequire(lib, "hipMemcpyHtoD");
        *(void **)&hip.hipMemcpyDtoH = gpuRequire(lib, "hipMemcpyDtoH");
        *(void **)&hip.hipModuleLaunchKernel = gpuRequire(lib, "hipModuleLaunchKernel");
        *(void **)&hip.hipDeviceSynchronize = gpuRequire(lib, "hipDeviceSynchronize");
        *(void **)&hip.hipGetErrorString = gpuRequire(lib, "hipGetErrorString");
        GPU(&hipDriver, hip.hipInit(0), "hipInit");
        hipDriver.ready = 1;
    }
    GPU(&hipDriver, hip.hipSetDevice(0), "hipSetDevice");
    return &hipDriver;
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
#define ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS 1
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
    GpuResult (*zeDriverGetLastErrorDescription)(void *, const char **); // since 1.6; may be missing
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

static void *levelZeroLoadModule(const void *code, char *log, size_t logSize, GpuResult *result)
{
    // the compiler puts the SPIR-V's size ahead of it (gpu.cpp)
    uint64_t size;
    memcpy(&size, code, sizeof(size));
    ze_module_desc_t desc = {ZE_STRUCTURE_TYPE_MODULE_DESC, NULL, ZE_MODULE_FORMAT_IL_SPIRV, (size_t)size,
                             (const uint8_t *)code + sizeof(size), "", NULL};
    void *module = NULL;
    void *buildLog = NULL;
    *result = ze.zeModuleCreate(ze.context, ze.device, &desc, &module, &buildLog);
    if (buildLog)
    {
        // why the driver could not compile it (a GPU without fp64 for a kernel on number[], say)
        if (*result != 0)
        {
            size_t size = logSize;
            ze.zeModuleBuildLogGetString(buildLog, &size, log);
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
    GpuResult r = ze.zeMemAllocDevice(ze.context, &desc, bytes, 8, ze.device, &p);
    *ptr = (GpuPtr)(uintptr_t)p;
    return r;
}
static GpuResult levelZeroFree(GpuPtr ptr) { return ze.zeMemFree(ze.context, (void *)(uintptr_t)ptr); }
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
static GpuResult levelZeroLaunch(void *fn, unsigned grid, unsigned block, int count, void **params,
                                 const size_t *sizes)
{
    GpuResult r = ze.zeKernelSetGroupSize(fn, block, 1, 1);
    // an array's data is reached through its header, not passed itself: the driver has to keep every device
    // allocation where the kernel can reach it
    if (r == 0)
        r = ze.zeKernelSetIndirectAccess(fn, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE);
    for (int k = 0; r == 0 && k < count; k++)
        r = ze.zeKernelSetArgumentValue(fn, (uint32_t)k, sizes[k], params[k]);
    ze_group_count_t groups = {grid, 1, 1};
    if (r == 0)
        r = ze.zeCommandListAppendLaunchKernel(ze.list, fn, &groups, NULL, 0, NULL);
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

static GpuDriver levelZeroDriver = {"level zero", 0, levelZeroLoadModule, levelZeroGetFunction, levelZeroAlloc,
                                    levelZeroFree, levelZeroToDevice, levelZeroToHost, levelZeroLaunch,
                                    levelZeroSynchronize, levelZeroErrorText};

static GpuDriver *levelZeroInit(void)
{
    if (levelZeroDriver.ready)
        return &levelZeroDriver;

    void *lib = gpuLoadFirst(levelZeroLibraries, "the Level Zero loader (ze_loader, Intel's GPU driver)");
    *(void **)&ze.zeInit = gpuRequire(lib, "zeInit");
    *(void **)&ze.zeDriverGet = gpuRequire(lib, "zeDriverGet");
    *(void **)&ze.zeDeviceGet = gpuRequire(lib, "zeDeviceGet");
    *(void **)&ze.zeDeviceGetProperties = gpuRequire(lib, "zeDeviceGetProperties");
    *(void **)&ze.zeContextCreate = gpuRequire(lib, "zeContextCreate");
    *(void **)&ze.zeCommandListCreateImmediate = gpuRequire(lib, "zeCommandListCreateImmediate");
    *(void **)&ze.zeMemAllocDevice = gpuRequire(lib, "zeMemAllocDevice");
    *(void **)&ze.zeMemFree = gpuRequire(lib, "zeMemFree");
    *(void **)&ze.zeCommandListAppendMemoryCopy = gpuRequire(lib, "zeCommandListAppendMemoryCopy");
    *(void **)&ze.zeCommandListHostSynchronize = gpuRequire(lib, "zeCommandListHostSynchronize");
    *(void **)&ze.zeModuleCreate = gpuRequire(lib, "zeModuleCreate");
    *(void **)&ze.zeModuleBuildLogGetString = gpuRequire(lib, "zeModuleBuildLogGetString");
    *(void **)&ze.zeModuleBuildLogDestroy = gpuRequire(lib, "zeModuleBuildLogDestroy");
    *(void **)&ze.zeKernelCreate = gpuRequire(lib, "zeKernelCreate");
    *(void **)&ze.zeKernelSetGroupSize = gpuRequire(lib, "zeKernelSetGroupSize");
    *(void **)&ze.zeKernelSetArgumentValue = gpuRequire(lib, "zeKernelSetArgumentValue");
    *(void **)&ze.zeKernelSetIndirectAccess = gpuRequire(lib, "zeKernelSetIndirectAccess");
    *(void **)&ze.zeCommandListAppendLaunchKernel = gpuRequire(lib, "zeCommandListAppendLaunchKernel");
    *(void **)&ze.zeDriverGetLastErrorDescription = gpuSym(lib, "zeDriverGetLastErrorDescription");

    // GPU drivers only (not the NPU's), and of their devices the first GPU
    if (ze.zeInit(ZE_INIT_FLAG_GPU_ONLY) == 0)
    {
        uint32_t driverCount = 0;
        ze.zeDriverGet(&driverCount, NULL);
        void *drivers[16];
        if (driverCount > 16)
            driverCount = 16;
        if (driverCount > 0 && ze.zeDriverGet(&driverCount, drivers) == 0)
        {
            for (uint32_t d = 0; d < driverCount && !ze.device; d++)
            {
                uint32_t deviceCount = 0;
                ze.zeDeviceGet(drivers[d], &deviceCount, NULL);
                void *devices[16];
                if (deviceCount > 16)
                    deviceCount = 16;
                if (deviceCount == 0 || ze.zeDeviceGet(drivers[d], &deviceCount, devices) != 0)
                    continue;
                for (uint32_t i = 0; i < deviceCount; i++)
                {
                    ze_device_properties_head_t properties;
                    memset(&properties, 0, sizeof(properties));
                    properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                    if (ze.zeDeviceGetProperties(devices[i], &properties) == 0 && properties.type == ZE_DEVICE_TYPE_GPU)
                    {
                        ze.driver = drivers[d];
                        ze.device = devices[i];
                        break;
                    }
                }
            }
        }
    }

    if (!ze.device)
    {
        fprintf(stderr, "tslang gpu (level zero): no Intel GPU (Level Zero finds no GPU device)\n");
        exit(1);
    }

    ze_context_desc_t contextDesc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, NULL, 0};
    GPU(&levelZeroDriver, ze.zeContextCreate(ze.driver, &contextDesc, &ze.context), "zeContextCreate");
    ze_command_queue_desc_t queueDesc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, NULL, 0, 0, 0,
                                         ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, 0};
    GPU(&levelZeroDriver, ze.zeCommandListCreateImmediate(ze.context, ze.device, &queueDesc, &ze.list),
        "zeCommandListCreateImmediate");
    levelZeroDriver.ready = 1;
    return &levelZeroDriver;
}

// ---- the launch, the same for all three

static void *gpuModule(GpuDriver *driver, const void *code)
{
    for (int i = 0; i < driver->moduleCount; i++)
        if (driver->moduleCode[i] == code)
            return driver->modules[i];

    char log[8192] = {0};
    GpuResult r = 0;
    void *module = driver->loadModule(code, log, sizeof(log), &r);
    if (r != 0)
    {
        if (log[0])
            fprintf(stderr, "%s\n", log);
        gpuFail(driver, "loading the kernel code", r);
    }
    if (driver->moduleCount < 16)
    {
        driver->moduleCode[driver->moduleCount] = code;
        driver->modules[driver->moduleCount++] = module;
    }
    return module;
}

typedef struct
{
    void *data;
    int64_t length;
    int64_t capacity;
} TsArray;

static void gpuLaunch(GpuDriver *driver, const void *code, const char *kernelName, int32_t n, int32_t argc,
                      const int32_t *kinds, const int64_t *argv)
{
    void *fn;
    GPU(driver, driver->getFunction(&fn, gpuModule(driver, code), kernelName), "finding the kernel");

    // kernel params: n, then one per argument (a device header pointer for an array)
    int64_t *slots = (int64_t *)calloc((size_t)argc + 1, sizeof(int64_t));
    void **params = (void **)calloc((size_t)argc + 1, sizeof(void *));
    GpuPtr *data = (GpuPtr *)calloc((size_t)argc + 1, sizeof(GpuPtr));
    GpuPtr *headers = (GpuPtr *)calloc((size_t)argc + 1, sizeof(GpuPtr));
    size_t *sizes = (size_t *)calloc((size_t)argc + 1, sizeof(size_t));

    int32_t count = n;
    params[0] = &count;
    sizes[0] = sizeof(count);
    for (int k = 0; k < argc; k++)
    {
        slots[k] = argv[k];
        if (kinds[k] > 0)
        {
            TsArray *array = (TsArray *)(intptr_t)argv[k];
            TsArray device = {0, 0, 0};
            if (array && array->length > 0)
            {
                size_t bytes = (size_t)array->length * (size_t)kinds[k];
                GPU(driver, driver->alloc(&data[k], bytes), "allocating device memory");
                GPU(driver, driver->toDevice(data[k], array->data, bytes), "copying to the device");
                device.data = (void *)(uintptr_t)data[k];
                device.length = device.capacity = array->length;
            }
            GPU(driver, driver->alloc(&headers[k], sizeof(TsArray)), "allocating device memory");
            GPU(driver, driver->toDevice(headers[k], &device, sizeof(TsArray)), "copying to the device");
            slots[k] = (int64_t)headers[k];
        }
        params[k + 1] = &slots[k];
        // an i32 (or an f32's bits) is 4 bytes, everything else (a pointer, an f64, an i64) 8
        sizes[k + 1] = kinds[k] == 0 ? 4 : 8;
    }

    unsigned block = 256;
    unsigned grid = (unsigned)((n + block - 1) / block);
    GPU(driver, driver->launch(fn, grid, block, argc + 1, params, sizes), "launching the kernel");
    GPU(driver, driver->synchronize(), "running the kernel");

    for (int k = 0; k < argc; k++)
    {
        if (kinds[k] <= 0)
            continue;
        TsArray *array = (TsArray *)(intptr_t)argv[k];
        if (data[k])
        {
            GPU(driver, driver->toHost(array->data, data[k], (size_t)array->length * (size_t)kinds[k]),
                "copying from the device");
            driver->free(data[k]);
        }
        driver->free(headers[k]);
    }

    free(slots);
    free(params);
    free(data);
    free(headers);
    free(sizes);
}

TSLANG_GPU_EXPORT void __tslang_cuda_launch(const char *ptx, const char *kernelName, int32_t n, int32_t argc,
                                            const int32_t *kinds, const int64_t *argv)
{
    if (n > 0)
        gpuLaunch(cudaInit(), ptx, kernelName, n, argc, kinds, argv);
}

TSLANG_GPU_EXPORT void __tslang_hip_launch(const void *codeObject, const char *kernelName, int32_t n, int32_t argc,
                                           const int32_t *kinds, const int64_t *argv)
{
    if (n > 0)
        gpuLaunch(hipInitDriver(), codeObject, kernelName, n, argc, kinds, argv);
}

TSLANG_GPU_EXPORT void __tslang_level_zero_launch(const void *spirv, const char *kernelName, int32_t n, int32_t argc,
                                                  const int32_t *kinds, const int64_t *argv)
{
    if (n > 0)
        gpuLaunch(levelZeroInit(), spirv, kernelName, n, argc, kinds, argv);
}
