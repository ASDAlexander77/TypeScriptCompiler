// Typed arrays as kernel arguments (docs/gpu.md): a kernel takes `a: Float32Array` (an array of floats inside it)
// or `a: float[]`, and a launch, an @gpu call, gpuReduce and a call on the CPU give it the typed array's own
// elements: a subarray's slice is all the kernel sees and all it changes. Needs a GPU and its driver, so it is not
// part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe gpu_typed_arrays.ts -o gpu_typed_arrays.exe     (or tslang --emit=jit gpu_typed_arrays.ts)

@kernel
function saxpy(i: int, x: Float32Array, y: Float32Array, a: float) {
    y[i] = a * x[i] + y[i];
}

@kernel
function addIndex(i: int, v: float[], ints: Int32Array) {
    v[i] = v[i] + i;
    ints[i] = ints[i] * 2 + v.length;
}

@kernel
function bytes(i: int, b: Uint8Array) {
    b[i] = b[i] + 1;
}

// the other integer typed arrays, each element one more
@kernel
function moreInts(i: int, a: Int8Array, b: Int16Array, c: Uint16Array, d: Uint32Array, e: BigInt64Array,
                  f: BigUint64Array) {
    a[i] = a[i] + 1;
    b[i] = b[i] + 1;
    c[i] = c[i] + 1;
    d[i] = d[i] + 1;
    e[i] = e[i] + 1;
    f[i] = f[i] + 1;
}

@kernel
function square(i: int, x: Float32Array): float {
    return x[i] * x[i];
}

@gpu
function negate(i: int, x: Float32Array) {
    x[i] = -x[i];
}

function main() {
    const n = 1000;
    const x = new Float32Array(n);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) { x[i] = i; y[i] = 1; }
    gpuLaunch(saxpy, n, x, y, 2);
    let wrong = 0;
    for (let i = 0; i < n; i++) if (y[i] != 2 * i + 1) wrong++;
    print("saxpy y[999] =", y[n - 1], "wrong =", wrong);
    assert(wrong == 0);

    // a subarray: the kernel sees its 100 elements, and changes no other
    const big = new Float32Array(300);
    for (let i = 0; i < 300; i++) big[i] = i;
    const middle = big.subarray(100, 200);
    const ints = new Int32Array(100);
    for (let i = 0; i < 100; i++) ints[i] = i;
    gpuLaunch(addIndex, 100, middle, ints);
    wrong = 0;
    for (let i = 0; i < 300; i++) {
        const expected = i >= 100 && i < 200 ? i + (i - 100) : i;
        if (big[i] != expected) wrong++;
    }
    for (let i = 0; i < 100; i++) if (ints[i] != i * 2 + 100) wrong++;
    print("subarray: big[150] =", big[150], "big[250] =", big[250], "wrong =", wrong);
    assert(wrong == 0);

    // a Float64Array where the kernel takes number[]
    const d = new Float64Array(10);
    for (let i = 0; i < 10; i++) d[i] = i + 0.5;
    gpuLaunch(doubled, 10, d);
    assert(d[3] == 7 && d[9] == 19);
    // and on the CPU, of a kernel that comes after this
    doubled(9, d);
    assert(d[9] == 38);

    const b = new Uint8Array(4);
    b[0] = 255; b[1] = 7;
    gpuLaunch(bytes, 4, b);
    assert(b[0] == 0 && b[1] == 8 && b[3] == 1);

    const i8 = new Int8Array(3);
    const i16 = new Int16Array(3);
    const u16 = new Uint16Array(3);
    const u32 = new Uint32Array(3);
    const i64 = new BigInt64Array(3);
    const u64 = new BigUint64Array(3);
    i8[0] = -128; i16[0] = -2; u16[0] = 65535; u32[0] = 7; i64[0] = -5; u64[0] = 9;
    gpuLaunch(moreInts, 3, i8, i16, u16, u32, i64, u64);
    print("ints:", i8[0], i16[0], u16[0], u32[0], i64[0], u64[0], i8[2]);
    assert(i8[0] == -127 && i16[0] == -1 && u16[0] == 0 && u32[0] == 8 && i64[0] == -4 && u64[0] == 10 && i8[2] == 1);

    // an empty one
    const empty = new Float32Array(0);
    gpuLaunch(saxpy, 0, empty, empty, 1);

    const sum = gpuReduce(square, 4, x);
    print("reduce: sum of squares of 0..3 =", sum);
    assert(sum == 14);

    negate(3, x);
    assert(x[0] == 0 && x[1] == -1 && x[2] == -2 && x[3] == 3);

    // on the CPU: the kernel writes the typed arrays themselves
    saxpy(5, x, y, 10);
    addIndex(0, middle, ints);
    assert(y[5] == 61 && big[100] == 100 && ints[0] == 100 * 2 + 100);

    // inside gpuBatch: kept on the GPU between the launches (gpu_batch_views.ts has more)
    gpuBatch(() => {
        for (let k = 0; k < 3; k++) gpuLaunch(saxpy, n, x, y, 1);
    });
    print("batch y[10] =", y[10]);
    assert(y[10] == 2 * 10 + 1 + 3 * 10);

    print("typed arrays: ok");
}

// after main: a call of it is given the Float64Array's view as a number[] all the same
@kernel
function doubled(i: int, d: number[]) {
    d[i] = d[i] * 2;
}
