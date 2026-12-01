/* tslang: what the fdlibm sources here take from newlib's math_config.h (newlib/libm/common/math_err.c's helpers),
   for the GPU math library (../gpumath.c): the results of an overflow, an underflow, a division by zero and an
   invalid operation. There is no errno on a GPU; the values are what IEEE arithmetic gives. */

#ifndef TSLANG_GPUMATH_MATH_CONFIG_H
#define TSLANG_GPUMATH_MATH_CONFIG_H

#include <stdint.h>

/* a signaling NaN: a NaN whose quiet bit (the mantissa's top one) is clear */
static inline int issignaling_inline(double x)
{
    ieee_double_shape_type u;
    u.value = x;
    return (u.parts.msw & 0x7ff80000) == 0x7ff00000 && ((u.parts.msw & 0x0007ffff) | u.parts.lsw) != 0;
}

static inline int issignalingf_inline(float x)
{
    ieee_float_shape_type u;
    u.value = x;
    return (u.word & 0x7fc00000) == 0x7f800000 && (u.word & 0x003fffff) != 0;
}

static inline double __math_oflow(__uint32_t sign)
{
    double huge = 0x1p769;
    return (sign ? -huge : huge) * huge;
}

static inline double __math_uflow(__uint32_t sign)
{
    double tiny = 0x1p-767;
    return (sign ? -tiny : tiny) * tiny;
}

static inline double __math_divzero(__uint32_t sign)
{
    return (sign ? -1.0 : 1.0) / 0.0;
}

static inline double __math_invalid(double x)
{
    return (x - x) / (x - x);
}

static inline float __math_oflowf(__uint32_t sign)
{
    float huge = 0x1p97f;
    return (sign ? -huge : huge) * huge;
}

static inline float __math_uflowf(__uint32_t sign)
{
    float tiny = 0x1p-95f;
    return (sign ? -tiny : tiny) * tiny;
}

static inline float __math_divzerof(__uint32_t sign)
{
    return (sign ? -1.0f : 1.0f) / 0.0f;
}

static inline float __math_invalidf(float x)
{
    return (x - x) / (x - x);
}

#endif
