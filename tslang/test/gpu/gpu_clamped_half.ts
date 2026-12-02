// Uint8ClampedArray and Float16Array as kernel arguments (docs/gpu.md). In a kernel a Uint8ClampedArray is a u8[]
// whose writes are clamped as JavaScript's are (into 0..255, rounded half to even, NaN 0), by `=`, `+=` and the
// rest, `++` and `--` too; a Float16Array is an f16[]: a write rounds to the nearest binary16, ties to even, too
// large is Infinity. Each kernel runs on the GPU and, the same, on the CPU, whose typed arrays are the default
// library's: the two agree. Needs a GPU and its driver, so it is not part of the test suite.
//
//   tslang --emit=exe gpu_clamped_half.ts -o gpu_clamped_half.exe     (or tslang --emit=jit gpu_clamped_half.ts)

@kernel
function scale(i: int, px: Uint8ClampedArray, by: number) {
    px[i] = px[i] * by;
}

@kernel
function darken(i: int, px: Uint8ClampedArray) {
    px[i] -= 300;
}

// each value as it is written: ties, the ends, NaN
@kernel
function put(i: int, px: Uint8ClampedArray, values: number[]) {
    px[i] = values[i];
}

// ++ and -- at the ends: 255 stays 255, 0 stays 0; a postfix's value is the element before
@kernel
function step(i: int, px: Uint8ClampedArray, before: int[]) {
    before[i] = px[i]++;
    ++px[i];
    if (i % 2 == 1) { px[i]--; --px[i]; --px[i]; }
}

@kernel
function half(i: int, h: Float16Array, x: number[]) {
    h[i] = h[i] * 2 + x[i];
}

@kernel
function halfSum(i: int, h: Float16Array): number {
    return h[i];
}

function clampedOf(values: number[]): Uint8ClampedArray {
    const a = new Uint8ClampedArray(values.length);
    for (let i = 0; i < values.length; i++) a[i] = values[i];
    return a;
}

function main() {
    // scaled past 255 on both
    const values: number[] = [];
    for (let i = 0; i < 1000; i++) values.push(i % 256);
    const gpu = clampedOf(values);
    const cpu = clampedOf(values);
    gpuLaunch(scale, 1000, gpu, 1.7);
    for (let i = 0; i < 1000; i++) scale(i, cpu, 1.7);
    gpuLaunch(darken, 500, gpu.subarray(0, 500));
    for (let i = 0; i < 500; i++) darken(i, cpu.subarray(0, 500));
    let wrong = 0;
    for (let i = 0; i < 1000; i++) if (gpu[i] != cpu[i]) wrong++;
    print("scale: gpu[200] =", gpu[200], "gpu[700] =", gpu[700], "gpu[100] =", gpu[100], "wrong =", wrong);
    assert(wrong == 0 && gpu[700] == 255 && gpu[200] == 0 && gpu[600] == cpu[600]);

    // ToUint8Clamp's cases
    const inputs: number[] = [0.5, 1.5, 2.5, 3.5, -1, 300, 0 / 0, 254.5, 254.51, 255.5, 1 / 0, -1 / 0, 127.49];
    const expected: number[] = [0, 2, 2, 4, 0, 255, 0, 254, 255, 255, 255, 0, 127];
    const ties = new Uint8ClampedArray(inputs.length);
    gpuLaunch(put, inputs.length, ties, inputs);
    const tiesCpu = new Uint8ClampedArray(inputs.length);
    for (let i = 0; i < inputs.length; i++) tiesCpu[i] = inputs[i];
    wrong = 0;
    for (let i = 0; i < inputs.length; i++) if (ties[i] != expected[i] || tiesCpu[i] != expected[i]) wrong++;
    print("ties:", ties[0], ties[1], ties[2], ties[3], ties[6], ties[7], ties[8], "wrong =", wrong);
    assert(wrong == 0);

    // ++ and -- at the ends
    const ends = clampedOf([254, 255, 0, 1, 100, 101]);
    const before: int[] = [0, 0, 0, 0, 0, 0];
    gpuLaunch(step, 6, ends, before);
    const endsCpu = clampedOf([254, 255, 0, 1, 100, 101]);
    const beforeCpu: int[] = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < 6; i++) step(i, endsCpu, beforeCpu);
    wrong = 0;
    for (let i = 0; i < 6; i++) if (ends[i] != endsCpu[i] || before[i] != beforeCpu[i]) wrong++;
    print("steps:", ends[0], ends[1], ends[2], ends[3], ends[4], ends[5], "before", before[1], "wrong =", wrong);
    // 254 -> 255 -> 255; 255 -> 255 -> 255, then three down: 252; 1 -> 2 -> 3, three down: 0
    assert(wrong == 0 && ends[0] == 255 && ends[1] == 252 && ends[3] == 0 && before[1] == 255);

    // Float16Array: rounding, the largest binary16, overflow to Infinity
    const n = 1000;
    const h = new Float16Array(n);
    const hCpu = new Float16Array(n);
    const x: number[] = [];
    for (let i = 0; i < n; i++) {
        h[i] = i * 0.1;
        hCpu[i] = i * 0.1;
        x.push(i == 999 ? 70000 : i == 998 ? 65504 - 998 * 0.1 * 2 : 0.001 * i);
    }
    gpuLaunch(half, n, h, x);
    for (let i = 0; i < n; i++) half(i, hCpu, x);
    wrong = 0;
    for (let i = 0; i < n; i++) if (h[i] != hCpu[i]) wrong++;
    print("half: h[3] =", h[3], "h[500] =", h[500], "h[999] =", h[999], "wrong =", wrong);
    assert(wrong == 0 && h[999] == 1 / 0);

    // gpuReduce of a Float16Array's elements, and one kept in gpuBatch
    const small = new Float16Array(64);
    for (let i = 0; i < 64; i++) small[i] = i * 0.5;
    const sum = gpuReduce(halfSum, 64, small);
    gpuBatch(() => {
        for (let k = 0; k < 4; k++) gpuLaunch(half, 64, small, x);
    });
    const smallCpu = new Float16Array(64);
    for (let i = 0; i < 64; i++) smallCpu[i] = i * 0.5;
    for (let k = 0; k < 4; k++) for (let i = 0; i < 64; i++) half(i, smallCpu, x);
    wrong = 0;
    for (let i = 0; i < 64; i++) if (small[i] != smallCpu[i]) wrong++;
    print("reduce:", sum, "batch: small[10] =", small[10], "wrong =", wrong);
    assert(sum == 63 * 64 / 4 && wrong == 0);

    print("clamped and half: ok");
}
