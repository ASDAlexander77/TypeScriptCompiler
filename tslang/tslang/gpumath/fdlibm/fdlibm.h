/* @(#)fdlibm.h 5.1 93/09/24 */
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

/* tslang: what the fdlibm sources here (newlib's copy, newlib/libm/math) need of newlib's fdlibm.h, for the GPU math
   library (../gpumath.c, docs/gpu.md). No C library: the few functions fdlibm takes from one are the compiler's
   builtins, which are LLVM intrinsics every GPU backend has. Little-endian, IEEE doubles and floats, denormals. */

#ifndef TSLANG_GPUMATH_FDLIBM_H
#define TSLANG_GPUMATH_FDLIBM_H

typedef int __int32_t;
typedef unsigned int __uint32_t;

#define fabs(x) __builtin_fabs(x)
#define fabsf(x) __builtin_fabsf(x)
#define floor(x) __builtin_floor(x)
#define floorf(x) __builtin_floorf(x)
#define copysign(x, y) __builtin_copysign(x, y)
#define copysignf(x, y) __builtin_copysignf(x, y)
#define sqrt(x) __builtin_sqrt(x)
#define __ieee754_sqrt(x) __builtin_sqrt(x)
#define __ieee754_sqrtf(x) __builtin_sqrtf(x)
#define finite(x) __builtin_isfinite(x)

/* the float word macros (newlib's fdlibm.h): IEEE floats with their largest exponent for Inf and NaN, and
   denormals */
#define FLT_UWORD_IS_FINITE(x) ((x) < 0x7f800000L)
#define FLT_UWORD_IS_NAN(x) ((x) > 0x7f800000L)
#define FLT_UWORD_IS_INFINITE(x) ((x) == 0x7f800000L)
#define FLT_UWORD_MAX 0x7f7fffffL
#define FLT_UWORD_EXP_MAX 0x43000000
#define FLT_UWORD_LOG_MAX 0x42b17217
#define FLT_UWORD_LOG_2MAX 0x42b2d4fc
#define FLT_UWORD_HALF_MAX (FLT_UWORD_MAX - (1L << 23))
#define FLT_LARGEST_EXP (FLT_UWORD_MAX >> 23)
#define FLT_UWORD_IS_ZERO(x) ((x) == 0)
#define FLT_UWORD_IS_SUBNORMAL(x) ((x) < 0x00800000L)
#define FLT_UWORD_MIN 0x00000001
#define FLT_UWORD_EXP_MIN 0x43160000
#define FLT_UWORD_LOG_MIN 0x42cff1b5
#define FLT_SMALLEST_EXP -23
#define FLT_RADIX 2

/* the words of a double (little-endian: the low word first) and of a float */
typedef union
{
    double value;
    struct
    {
        __uint32_t lsw;
        __uint32_t msw;
    } parts;
} ieee_double_shape_type;

typedef union
{
    float value;
    __uint32_t word;
} ieee_float_shape_type;

#define EXTRACT_WORDS(ix0, ix1, d)                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_double_shape_type ew_u;                                                                                   \
        ew_u.value = (d);                                                                                              \
        (ix0) = ew_u.parts.msw;                                                                                        \
        (ix1) = ew_u.parts.lsw;                                                                                        \
    } while (0)

#define GET_HIGH_WORD(i, d)                                                                                            \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_double_shape_type gh_u;                                                                                   \
        gh_u.value = (d);                                                                                              \
        (i) = gh_u.parts.msw;                                                                                          \
    } while (0)

#define GET_LOW_WORD(i, d)                                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_double_shape_type gl_u;                                                                                   \
        gl_u.value = (d);                                                                                              \
        (i) = gl_u.parts.lsw;                                                                                          \
    } while (0)

#define INSERT_WORDS(d, ix0, ix1)                                                                                      \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_double_shape_type iw_u;                                                                                   \
        iw_u.parts.msw = (ix0);                                                                                        \
        iw_u.parts.lsw = (ix1);                                                                                        \
        (d) = iw_u.value;                                                                                              \
    } while (0)

#define SET_HIGH_WORD(d, v)                                                                                            \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_double_shape_type sh_u;                                                                                   \
        sh_u.value = (d);                                                                                              \
        sh_u.parts.msw = (v);                                                                                          \
        (d) = sh_u.value;                                                                                              \
    } while (0)

#define SET_LOW_WORD(d, v)                                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_double_shape_type sl_u;                                                                                   \
        sl_u.value = (d);                                                                                              \
        sl_u.parts.lsw = (v);                                                                                          \
        (d) = sl_u.value;                                                                                              \
    } while (0)

#define GET_FLOAT_WORD(i, d)                                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_float_shape_type gf_u;                                                                                    \
        gf_u.value = (d);                                                                                              \
        (i) = gf_u.word;                                                                                               \
    } while (0)

#define SET_FLOAT_WORD(d, i)                                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        ieee_float_shape_type sf_u;                                                                                    \
        sf_u.word = (i);                                                                                               \
        (d) = sf_u.value;                                                                                              \
    } while (0)

/* the functions the sources call one another by */
double __ieee754_acos(double);
double __ieee754_acosh(double);
double __ieee754_asin(double);
double __ieee754_atan2(double, double);
double __ieee754_atanh(double);
double __ieee754_cosh(double);
double __ieee754_exp(double);
double __ieee754_log(double);
double __ieee754_log10(double);
double __ieee754_pow(double, double);
__int32_t __ieee754_rem_pio2(double, double *);
double __ieee754_sinh(double);
double __kernel_sin(double, double, int);
double __kernel_cos(double, double);
double __kernel_tan(double, double, int);
int __kernel_rem_pio2(double *, double *, int, int, int, const __int32_t *);
double sin(double);
double cos(double);
double tan(double);
double atan(double);
double tanh(double);
double asinh(double);
double expm1(double);
double log1p(double);
double cbrt(double);
double scalbn(double, int);

float __ieee754_acosf(float);
float __ieee754_acoshf(float);
float __ieee754_asinf(float);
float __ieee754_atan2f(float, float);
float __ieee754_atanhf(float);
float __ieee754_coshf(float);
float __ieee754_expf(float);
float __ieee754_logf(float);
float __ieee754_log10f(float);
float __ieee754_powf(float, float);
__int32_t __ieee754_rem_pio2f(float, float *);
float __ieee754_sinhf(float);
float __kernel_sinf(float, float, int);
float __kernel_cosf(float, float);
float __kernel_tanf(float, float, int);
int __kernel_rem_pio2f(float *, float *, int, int, int, const __int32_t *);
float sinf(float);
float cosf(float);
float tanf(float);
float atanf(float);
float tanhf(float);
float asinhf(float);
float expm1f(float);
float log1pf(float);
float cbrtf(float);
float scalbnf(float, int);

#endif
