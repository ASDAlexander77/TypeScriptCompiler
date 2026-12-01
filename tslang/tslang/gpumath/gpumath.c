// The GPU's Math library (docs/gpu.md): what a kernel's Math.sin, Math.exp, Math.pow, ... become on the GPU. NVIDIA's
// and AMD's backends have no device math library of their own without their SDKs (libdevice, ROCm's ocml), so the
// functions are Sun's fdlibm (fdlibm/, newlib's copy: the classic double functions and the float ones that work in
// float only), compiled to LLVM IR by generate.cmake into gpumath.ll, which tslang carries and links into a kernel
// that calls one (tslang/gpu.cpp). The same code then runs on every GPU, and on Intel's too (whose SPIR-V has its
// own, but would give other last bits).
//
// Each function is `tslang_gpu_<name>` for a double and `tslang_gpu_<name>f` for a float (a kernel's float values
// stay floats: most Intel GPUs have no 64-bit floats). The results are fdlibm's, which are JavaScript's in every
// special case (Math.pow(1, NaN) is NaN, as fdlibm's pow gives and C's does not) and within an ulp or so otherwise.

#include "fdlibm/fdlibm.h"

#define TSLANG_GPU_MATH1(name, impl, implf)                                                                            \
    double tslang_gpu_##name(double x)                                                                                 \
    {                                                                                                                  \
        return impl(x);                                                                                                \
    }                                                                                                                  \
    float tslang_gpu_##name##f(float x)                                                                                \
    {                                                                                                                  \
        return implf(x);                                                                                               \
    }

#define TSLANG_GPU_MATH2(name, impl, implf)                                                                            \
    double tslang_gpu_##name(double x, double y)                                                                       \
    {                                                                                                                  \
        return impl(x, y);                                                                                             \
    }                                                                                                                  \
    float tslang_gpu_##name##f(float x, float y)                                                                       \
    {                                                                                                                  \
        return implf(x, y);                                                                                            \
    }

TSLANG_GPU_MATH1(sin, sin, sinf)
TSLANG_GPU_MATH1(cos, cos, cosf)
TSLANG_GPU_MATH1(tan, tan, tanf)
TSLANG_GPU_MATH1(asin, __ieee754_asin, __ieee754_asinf)
TSLANG_GPU_MATH1(acos, __ieee754_acos, __ieee754_acosf)
TSLANG_GPU_MATH1(atan, atan, atanf)
TSLANG_GPU_MATH2(atan2, __ieee754_atan2, __ieee754_atan2f)
TSLANG_GPU_MATH1(sinh, __ieee754_sinh, __ieee754_sinhf)
TSLANG_GPU_MATH1(cosh, __ieee754_cosh, __ieee754_coshf)
TSLANG_GPU_MATH1(tanh, tanh, tanhf)
TSLANG_GPU_MATH1(asinh, asinh, asinhf)
TSLANG_GPU_MATH1(acosh, __ieee754_acosh, __ieee754_acoshf)
TSLANG_GPU_MATH1(atanh, __ieee754_atanh, __ieee754_atanhf)
TSLANG_GPU_MATH1(exp, __ieee754_exp, __ieee754_expf)
TSLANG_GPU_MATH1(expm1, expm1, expm1f)
TSLANG_GPU_MATH1(log, __ieee754_log, __ieee754_logf)
TSLANG_GPU_MATH1(log10, __ieee754_log10, __ieee754_log10f)
TSLANG_GPU_MATH1(log1p, log1p, log1pf)
TSLANG_GPU_MATH2(pow, __ieee754_pow, __ieee754_powf)
TSLANG_GPU_MATH1(cbrt, cbrt, cbrtf)

// log2, which fdlibm has not: the exponent, plus the log of what is left in [sqrt(1/2), sqrt(2)), so that a power
// of two is exactly its exponent (Math.log2(8) is 3)
static const double ivln2 = 1.44269504088896338700e+00; // 1/ln2
static const float ivln2f = 1.4426950216e+00f;

double tslang_gpu_log2(double x)
{
    __int32_t hx, lx, k = 0;
    EXTRACT_WORDS(hx, lx, x);
    // 0, negative, Inf, NaN: log's own answers (-Inf, NaN, Inf, NaN), which ivln2 keeps
    if (hx <= 0 || hx >= 0x7ff00000)
    {
        return __ieee754_log(x) * ivln2;
    }

    if (hx < 0x00100000)
    {
        // subnormal: scaled up by 2^54
        x *= 18014398509481984.0;
        k = -54;
        GET_HIGH_WORD(hx, x);
    }

    k += (hx >> 20) - 1023;
    hx &= 0x000fffff;
    // into [1, 2), then [sqrt(1/2), sqrt(2))
    if (hx > 0x6a09e)
    {
        k += 1;
        SET_HIGH_WORD(x, hx | 0x3fe00000);
    }
    else
    {
        SET_HIGH_WORD(x, hx | 0x3ff00000);
    }

    return (double)k + __ieee754_log(x) * ivln2;
}

float tslang_gpu_log2f(float x)
{
    __int32_t hx, k = 0;
    GET_FLOAT_WORD(hx, x);
    if (hx <= 0 || hx >= 0x7f800000)
    {
        return __ieee754_logf(x) * ivln2f;
    }

    if (hx < 0x00800000)
    {
        // subnormal: scaled up by 2^25
        x *= 33554432.0f;
        k = -25;
        GET_FLOAT_WORD(hx, x);
    }

    k += (hx >> 23) - 127;
    hx &= 0x007fffff;
    if (hx > 0x3504f3)
    {
        k += 1;
        SET_FLOAT_WORD(x, hx | 0x3f000000);
    }
    else
    {
        SET_FLOAT_WORD(x, hx | 0x3f800000);
    }

    return (float)k + __ieee754_logf(x) * ivln2f;
}
