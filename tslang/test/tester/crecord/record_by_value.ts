// C functions (record_host.c) returning and taking records by value: a declared function's record
// result and record parameters, as the host C compiler's ABI passes them (GitHub #1190).
type Vec2 = [x: f32, y: f32];
type Vec3 = [x: f32, y: f32, z: f32];
type Vec4 = [x: f32, y: f32, z: f32, w: f32];
type IVec2 = [x: s32, y: s32];
type IntFloat = [a: s32, b: f32];
type DoubleLong = [a: f64, b: s64];
type Double2 = [a: f64, b: f64];
type Float1 = [a: f32];
type Float5 = [a: f32, b: f32, c: f32, d: f32, e: f32];
type Long3 = [a: s64, b: s64, c: s64];
type Int3 = [a: s32, b: s32, c: s32];
type Byte1 = [a: u8];

declare function rec_vec2(x: f32, y: f32): Vec2;
declare function rec_vec3(x: f32, y: f32, z: f32): Vec3;
declare function rec_vec4(x: f32, y: f32, z: f32, w: f32): Vec4;
declare function rec_ivec2(x: s32, y: s32): IVec2;
declare function rec_int_float(a: s32, b: f32): IntFloat;
declare function rec_double_long(a: f64, b: s64): DoubleLong;
declare function rec_double2(a: f64, b: f64): Double2;
declare function rec_float1(a: f32): Float1;
declare function rec_float5(a: f32): Float5;
declare function rec_long3(a: s64): Long3;
declare function rec_int3(a: s32): Int3;
declare function rec_byte1(a: u8): Byte1;

declare function rec_vec2_weigh(v: Vec2): f32;
declare function rec_vec3_weigh(v: Vec3): f32;
declare function rec_vec4_weigh(v: Vec4): f32;
declare function rec_ivec2_weigh(v: IVec2): s32;
declare function rec_int_float_weigh(v: IntFloat): f64;
declare function rec_double_long_weigh(v: DoubleLong): f64;
declare function rec_double2_weigh(v: Double2): f64;
declare function rec_float1_weigh(v: Float1): f32;
declare function rec_float5_weigh(v: Float5): f32;
declare function rec_long3_weigh(v: Long3): s64;
declare function rec_int3_weigh(v: Int3): s32;
declare function rec_byte1_weigh(v: Byte1): s32;

declare function rec_after_ints(a: s32, b: s32, c: s32, d: s32, e: s32, v: IVec2): s32;
declare function rec_after_doubles(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64, g: f64, v: Double2, h: f64): f64;
declare function rec_vec3_add(a: Vec3, scale: f32, b: Vec3): Vec3;
declare function rec_vec4_clobber(v: Vec4): f32;

let failed = 0;
function check(what: string, got: number, expected: number) {
    if (got != expected) {
        print("FAIL", what, "got", got, "expected", expected);
        failed++;
    }
}

function results() {
    const a = rec_vec2(1.5, 2.5);
    check("vec2.x", a.x, 1.5); check("vec2.y", a.y, 2.5);
    const b = rec_vec3(1.5, 2.5, 3.5);
    check("vec3.x", b.x, 1.5); check("vec3.y", b.y, 2.5); check("vec3.z", b.z, 3.5);
    const c = rec_vec4(1.5, 2.5, 3.5, 4.5);
    check("vec4.x", c.x, 1.5); check("vec4.y", c.y, 2.5); check("vec4.z", c.z, 3.5); check("vec4.w", c.w, 4.5);
    const d = rec_ivec2(7, 9);
    check("ivec2.x", d.x, 7); check("ivec2.y", d.y, 9);
    const e = rec_int_float(-7, 2.5);
    check("int_float.a", e.a, -7); check("int_float.b", e.b, 2.5);
    const f = rec_double_long(1.25, 1234567890123);
    check("double_long.a", f.a, 1.25); check("double_long.b", f.b, 1234567890123);
    const g = rec_double2(1.25, 2.75);
    check("double2.a", g.a, 1.25); check("double2.b", g.b, 2.75);
    const h = rec_float1(6.5);
    check("float1.a", h.a, 6.5);
    const i = rec_float5(1);
    check("float5.a", i.a, 1); check("float5.b", i.b, 2); check("float5.c", i.c, 3); check("float5.d", i.d, 4); check("float5.e", i.e, 5);
    const j = rec_long3(5);
    check("long3.a", j.a, 5); check("long3.b", j.b, 6); check("long3.c", j.c, 7);
    const k = rec_int3(5);
    check("int3.a", k.a, 5); check("int3.b", k.b, 6); check("int3.c", k.c, 7);
    const l = rec_byte1(200);
    check("byte1.a", l.a, 200);
}

function params() {
    const v2: Vec2 = [1, 2];
    check("vec2 by value", rec_vec2_weigh(v2), 21);
    const v3: Vec3 = [1, 2, 3];
    check("vec3 by value", rec_vec3_weigh(v3), 321);
    const v4: Vec4 = [1, 2, 3, 4];
    check("vec4 by value", rec_vec4_weigh(v4), 4321);
    const iv: IVec2 = [7, 9];
    check("ivec2 by value", rec_ivec2_weigh(iv), 97);
    const intFloat: IntFloat = [3, 4.5];
    check("int_float by value", rec_int_float_weigh(intFloat), 48);
    const doubleLong: DoubleLong = [0.5, 4];
    check("double_long by value", rec_double_long_weigh(doubleLong), 40.5);
    const double2: Double2 = [0.5, 4];
    check("double2 by value", rec_double2_weigh(double2), 40.5);
    const float1: Float1 = [2.5];
    check("float1 by value", rec_float1_weigh(float1), 7.5);
    const float5: Float5 = [1, 2, 3, 4, 5];
    check("float5 by value", rec_float5_weigh(float5), 54321);
    const long3: Long3 = [1, 2, 3];
    check("long3 by value", rec_long3_weigh(long3), 321);
    const int3: Int3 = [1, 2, 3];
    check("int3 by value", rec_int3_weigh(int3), 321);
    const byte1: Byte1 = [7];
    check("byte1 by value", rec_byte1_weigh(byte1), 21);

    check("after ints", rec_after_ints(1, 2, 3, 4, 5, iv), 15 + 700 + 9000);
    const late: Double2 = [3, 5];
    check("after doubles", rec_after_doubles(1, 1, 1, 1, 1, 1, 1, late, 2), 7 + 300 + 5000 + 20000);

    const sum = rec_vec3_add(v3, 2, [10, 20, 30]);
    check("add.x", sum.x, 21); check("add.y", sum.y, 42); check("add.z", sum.z, 63);

    check("clobber", rec_vec4_clobber(v4), 9);
    check("clobber kept", rec_vec4_weigh(v4), 4321);
}

// a call that may throw is an invoke: the record read back where it returns to
function inTry() {
    try {
        const b = rec_vec3(4.5, 5.5, 6.5);
        check("try vec3.x", b.x, 4.5); check("try vec3.y", b.y, 5.5); check("try vec3.z", b.z, 6.5);
        const s = rec_vec3_add(b, 1, b);
        check("try add.z", s.z, 13);
        check("try weigh", rec_vec3_weigh(b), 4.5 + 55 + 650);
    } catch (e) {
        print("FAIL caught");
        failed++;
    }
}

function main() {
    results();
    params();
    inTry();
    if (failed == 0) print("done.");
    else print("FAILED", failed);
}
