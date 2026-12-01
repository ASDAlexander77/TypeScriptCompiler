// tslang GPU launcher (prototype): runs a kernel the compiler outlined into PTX through the CUDA driver API.
//
// No CUDA toolkit is needed at build or run time: the driver (nvcuda.dll / libcuda.so.1) is loaded on the
// first launch and the few entry points used are looked up by name. The PTX is JIT-compiled by the driver
// for whatever GPU is present.
//
// Arguments are passed as one int64 slot each, described by `kinds`:
//   kinds[k] > 0   a tslang array (pointer to its { ptr data, i64 length, i64 capacity } header) whose elements
//                  are kinds[k] bytes: its data is copied to the device, a device header made for it, and the
//                  data copied back after the kernel ran
//   kinds[k] == 0  an i32 scalar
//   kinds[k] == -1 an f64 scalar (its bits)
//   kinds[k] == -2 an i64 scalar
// The kernel itself is `kernelName(i32 n, args...)`, run on n threads (one per index).

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define TSLANG_GPU_EXPORT
static void *gpuLoadDriver(void) { return (void *)LoadLibraryA("nvcuda.dll"); }
static void *gpuSym(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
#else
#include <dlfcn.h>
#define TSLANG_GPU_EXPORT __attribute__((visibility("default")))
static void *gpuLoadDriver(void) { return dlopen("libcuda.so.1", RTLD_NOW); }
static void *gpuSym(void *lib, const char *name) { return dlsym(lib, name); }
#endif

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;

static struct
{
    int ready; // 0 = not tried, 1 = ok, -1 = failed
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuModuleLoadDataEx)(CUmodule *, const void *, unsigned, int *, void **);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                               void *, void **, void **);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuGetErrorString)(CUresult, const char **);
    CUcontext ctx;
    // one module per PTX text (the compiler emits each program's PTX once)
    const char *modulePtx[16];
    CUmodule modules[16];
    int moduleCount;
} gpu;

static void gpuFail(const char *what, CUresult r)
{
    const char *text = "";
    if (gpu.cuGetErrorString)
        gpu.cuGetErrorString(r, &text);
    fprintf(stderr, "tslang gpu: %s failed (%d %s)\n", what, r, text ? text : "");
    exit(1);
}

#define CU(call, what)                                                                                                 \
    do                                                                                                                 \
    {                                                                                                                  \
        CUresult r_ = (call);                                                                                          \
        if (r_ != 0)                                                                                                   \
            gpuFail(what, r_);                                                                                         \
    } while (0)

static void gpuInit(void)
{
    if (gpu.ready)
        return;
    gpu.ready = -1;
    void *lib = gpuLoadDriver();
    if (!lib)
    {
        fprintf(stderr, "tslang gpu: the NVIDIA driver (nvcuda) is not installed\n");
        exit(1);
    }
#define SYM(field, name)                                                                                               \
    *(void **)&gpu.field = gpuSym(lib, name);                                                                          \
    if (!gpu.field)                                                                                                    \
    {                                                                                                                  \
        fprintf(stderr, "tslang gpu: the driver has no %s\n", name);                                                  \
        exit(1);                                                                                                       \
    }
    SYM(cuInit, "cuInit");
    SYM(cuDeviceGet, "cuDeviceGet");
    SYM(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    SYM(cuCtxSetCurrent, "cuCtxSetCurrent");
    SYM(cuModuleLoadDataEx, "cuModuleLoadDataEx");
    SYM(cuModuleGetFunction, "cuModuleGetFunction");
    SYM(cuMemAlloc, "cuMemAlloc_v2");
    SYM(cuMemFree, "cuMemFree_v2");
    SYM(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    SYM(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    SYM(cuLaunchKernel, "cuLaunchKernel");
    SYM(cuCtxSynchronize, "cuCtxSynchronize");
    SYM(cuGetErrorString, "cuGetErrorString");
#undef SYM
    CUdevice dev;
    CU(gpu.cuInit(0), "cuInit");
    CU(gpu.cuDeviceGet(&dev, 0), "cuDeviceGet");
    CU(gpu.cuDevicePrimaryCtxRetain(&gpu.ctx, dev), "cuDevicePrimaryCtxRetain");
    gpu.ready = 1;
}

static CUmodule gpuModule(const char *ptx)
{
    for (int i = 0; i < gpu.moduleCount; i++)
        if (gpu.modulePtx[i] == ptx)
            return gpu.modules[i];

    // the driver's JIT log says why PTX does not compile
    char log[8192] = {0};
    int options[] = {5 /*CU_JIT_ERROR_LOG_BUFFER*/, 6 /*CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES*/};
    void *values[] = {log, (void *)(uintptr_t)sizeof(log)};
    CUmodule module;
    CUresult r = gpu.cuModuleLoadDataEx(&module, ptx, 2, options, values);
    if (r != 0)
    {
        fprintf(stderr, "%s\n", log);
        gpuFail("loading the PTX", r);
    }
    if (gpu.moduleCount < 16)
    {
        gpu.modulePtx[gpu.moduleCount] = ptx;
        gpu.modules[gpu.moduleCount++] = module;
    }
    return module;
}

typedef struct
{
    void *data;
    int64_t length;
    int64_t capacity;
} TsArray;

TSLANG_GPU_EXPORT void __tslang_gpu_launch(const char *ptx, const char *kernelName, int32_t n, int32_t argc,
                                           const int32_t *kinds, const int64_t *argv)
{
    if (n <= 0)
        return;
    gpuInit();
    CU(gpu.cuCtxSetCurrent(gpu.ctx), "cuCtxSetCurrent");

    CUfunction fn;
    CU(gpu.cuModuleGetFunction(&fn, gpuModule(ptx), kernelName), "cuModuleGetFunction");

    // kernel params: n, then one per argument (a device header pointer for an array)
    int64_t *slots = (int64_t *)calloc((size_t)argc + 1, sizeof(int64_t));
    void **params = (void **)calloc((size_t)argc + 1, sizeof(void *));
    CUdeviceptr *data = (CUdeviceptr *)calloc((size_t)argc + 1, sizeof(CUdeviceptr));
    CUdeviceptr *headers = (CUdeviceptr *)calloc((size_t)argc + 1, sizeof(CUdeviceptr));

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
                CU(gpu.cuMemAlloc(&data[k], bytes), "cuMemAlloc");
                CU(gpu.cuMemcpyHtoD(data[k], array->data, bytes), "cuMemcpyHtoD");
                device.data = (void *)(uintptr_t)data[k];
                device.length = device.capacity = array->length;
            }
            CU(gpu.cuMemAlloc(&headers[k], sizeof(TsArray)), "cuMemAlloc");
            CU(gpu.cuMemcpyHtoD(headers[k], &device, sizeof(TsArray)), "cuMemcpyHtoD");
            slots[k] = (int64_t)headers[k];
        }
        params[k + 1] = &slots[k];
    }

    unsigned block = 256;
    unsigned grid = (unsigned)((n + block - 1) / block);
    CU(gpu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, NULL, params, NULL), "cuLaunchKernel");
    CU(gpu.cuCtxSynchronize(), "running the kernel");

    for (int k = 0; k < argc; k++)
    {
        if (kinds[k] <= 0)
            continue;
        TsArray *array = (TsArray *)(intptr_t)argv[k];
        if (data[k])
        {
            CU(gpu.cuMemcpyDtoH(array->data, data[k], (size_t)array->length * (size_t)kinds[k]), "cuMemcpyDtoH");
            gpu.cuMemFree(data[k]);
        }
        gpu.cuMemFree(headers[k]);
    }

    free(slots);
    free(params);
    free(data);
    free(headers);
}
