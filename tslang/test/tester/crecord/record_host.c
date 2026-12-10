// C functions taking and returning small records by value (record_by_value.ts), as a C library's
// vector type (typedef struct { float x, y, z; } vec3) is: built by the host's C compiler, so each
// record travels as that compiler's C ABI passes it - in integer or SSE registers, through a hidden
// pointer, by a pointer to a copy or on the stack. Every field is weighed differently, so a field
// read from the wrong place shows.

#include <stdint.h>

#ifdef _WIN32
#define REC_EXPORT __declspec(dllexport)
#else
#define REC_EXPORT __attribute__((visibility("default")))
#endif

typedef struct { float x, y; } Vec2;
typedef struct { float x, y, z; } Vec3;
typedef struct { float x, y, z, w; } Vec4;
typedef struct { int32_t x, y; } IVec2;
typedef struct { int32_t a; float b; } IntFloat;
typedef struct { double a; int64_t b; } DoubleLong;
typedef struct { double a, b; } Double2;
typedef struct { float a; } Float1;
typedef struct { float a, b, c, d, e; } Float5;
typedef struct { int64_t a, b, c; } Long3;
typedef struct { int32_t a, b, c; } Int3;
typedef struct { uint8_t a; } Byte1;

REC_EXPORT Vec2 rec_vec2(float x, float y) { Vec2 v = { x, y }; return v; }
REC_EXPORT Vec3 rec_vec3(float x, float y, float z) { Vec3 v = { x, y, z }; return v; }
REC_EXPORT Vec4 rec_vec4(float x, float y, float z, float w) { Vec4 v = { x, y, z, w }; return v; }
REC_EXPORT IVec2 rec_ivec2(int32_t x, int32_t y) { IVec2 v = { x, y }; return v; }
REC_EXPORT IntFloat rec_int_float(int32_t a, float b) { IntFloat v = { a, b }; return v; }
REC_EXPORT DoubleLong rec_double_long(double a, int64_t b) { DoubleLong v = { a, b }; return v; }
REC_EXPORT Double2 rec_double2(double a, double b) { Double2 v = { a, b }; return v; }
REC_EXPORT Float1 rec_float1(float a) { Float1 v = { a }; return v; }
REC_EXPORT Float5 rec_float5(float a) { Float5 v = { a, a + 1, a + 2, a + 3, a + 4 }; return v; }
REC_EXPORT Long3 rec_long3(int64_t a) { Long3 v = { a, a + 1, a + 2 }; return v; }
REC_EXPORT Int3 rec_int3(int32_t a) { Int3 v = { a, a + 1, a + 2 }; return v; }
REC_EXPORT Byte1 rec_byte1(uint8_t a) { Byte1 v = { a }; return v; }

REC_EXPORT float rec_vec2_weigh(Vec2 v) { return v.x + v.y * 10; }
REC_EXPORT float rec_vec3_weigh(Vec3 v) { return v.x + v.y * 10 + v.z * 100; }
REC_EXPORT float rec_vec4_weigh(Vec4 v) { return v.x + v.y * 10 + v.z * 100 + v.w * 1000; }
REC_EXPORT int32_t rec_ivec2_weigh(IVec2 v) { return v.x + v.y * 10; }
REC_EXPORT double rec_int_float_weigh(IntFloat v) { return v.a + v.b * 10; }
REC_EXPORT double rec_double_long_weigh(DoubleLong v) { return v.a + (double)v.b * 10; }
REC_EXPORT double rec_double2_weigh(Double2 v) { return v.a + v.b * 10; }
REC_EXPORT float rec_float1_weigh(Float1 v) { return v.a * 3; }
REC_EXPORT float rec_float5_weigh(Float5 v) { return v.a + v.b * 10 + v.c * 100 + v.d * 1000 + v.e * 10000; }
REC_EXPORT int64_t rec_long3_weigh(Long3 v) { return v.a + v.b * 10 + v.c * 100; }
REC_EXPORT int32_t rec_int3_weigh(Int3 v) { return v.a + v.b * 10 + v.c * 100; }
REC_EXPORT int32_t rec_byte1_weigh(Byte1 v) { return v.a * 3; }

// a record after the integer registers are taken (SysV: on the stack), and after the SSE ones
REC_EXPORT int32_t rec_after_ints(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, IVec2 v)
{
    return a + b + c + d + e + v.x * 100 + v.y * 1000;
}

REC_EXPORT double rec_after_doubles(double a, double b, double c, double d, double e, double f, double g, Double2 v, double h)
{
    return a + b + c + d + e + f + g + v.a * 100 + v.b * 1000 + h * 10000;
}

// records in, a record out (through the hidden pointer on MSVC x64), with scalars between them
REC_EXPORT Vec3 rec_vec3_add(Vec3 a, float scale, Vec3 b)
{
    Vec3 v = { a.x + b.x * scale, a.y + b.y * scale, a.z + b.z * scale };
    return v;
}

// the callee may change the copy it is given: the caller's record stays as it was
REC_EXPORT float rec_vec4_clobber(Vec4 v)
{
    float sum = v.x + v.y + v.z + v.w;
    v.x = v.y = v.z = v.w = -1;
    return sum + v.x;
}
