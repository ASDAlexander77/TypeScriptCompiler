// tslang GPU launcher (prototype): runs a kernel the compiler outlined (tslang/gpu.cpp) on an NVIDIA GPU through
// the CUDA driver API (__tslang_cuda_launch, the code is PTX) or on an AMD GPU through HIP (__tslang_hip_launch,
// the code is a code object for the GPU's gfx architecture).
//
// No CUDA toolkit or HIP SDK is needed at build time: the driver library (nvcuda.dll / libcuda.so.1, or
// amdhip64_*.dll / libamdhip64.so) is loaded on the first launch and the few entry points used are looked up by
// name.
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
#else
#include <dlfcn.h>
#define TSLANG_GPU_EXPORT __attribute__((visibility("default")))
static void *gpuLoad(const char *name) { return dlopen(name, RTLD_NOW); }
static void *gpuSym(void *lib, const char *name) { return dlsym(lib, name); }
static const char *cudaLibraries[] = {"libcuda.so.1", NULL};
static const char *hipLibraries[] = {"libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so", NULL};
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
    GpuResult (*launch)(void *fn, unsigned grid, unsigned block, void **params);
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
static GpuResult cudaLaunch(void *fn, unsigned grid, unsigned block, void **params)
{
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
static GpuResult hipLaunch(void *fn, unsigned grid, unsigned block, void **params)
{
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

// ---- the launch, the same for both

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

    int32_t count = n;
    params[0] = &count;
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
    }

    unsigned block = 256;
    unsigned grid = (unsigned)((n + block - 1) / block);
    GPU(driver, driver->launch(fn, grid, block, params), "launching the kernel");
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
