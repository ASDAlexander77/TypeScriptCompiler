// gpuMin and gpuMax (docs/gpu.md): the least and the greatest of what a kernel returns for i in [0, n), as Math.min
// and Math.max take them. Checked against the CPU for numbers, floats and ints, with a NaN, of none, -0 against 0,
// and inside gpuBatch. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt
// compiles kernels on these). It prints:
//
//   extremes: ok
//
//   tslang --emit=exe gpu_extremes.ts -o gpu_extremes.exe     (or tslang --emit=jit gpu_extremes.ts)

@kernel
function value(i: int, a: number[]): number {
    return a[i];
}

@kernel
function floatValue(i: int, a: float[]): float {
    return a[i];
}

@kernel
function intValue(i: int, a: int[]): int {
    return a[i];
}

// the distance of point i from (0.5, 0.5)
@kernel
function distance(i: int, xs: number[], ys: number[]): number {
    const dx = xs[i] - 0.5;
    const dy = ys[i] - 0.5;
    return Math.sqrt(dx * dx + dy * dy);
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 1000000;
    const a: number[] = [];
    const f: float[] = [];
    const ints: int[] = [];
    let seed = 12345;
    for (let i = 0; i < n; i++) {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        const v = seed / 2147483648 - 0.5;
        a.push(v * 1000);
        f.push(v * 1000);
        ints.push(seed % 100000 - 50000);
    }

    let cpuMin = Infinity;
    let cpuMax = -Infinity;
    let fMin: float = Infinity;
    let fMax: float = -Infinity;
    let iMin: int = 2147483647;
    let iMax: int = -2147483648;
    for (let i = 0; i < n; i++) {
        cpuMin = Math.min(cpuMin, a[i]);
        cpuMax = Math.max(cpuMax, a[i]);
        if (f[i] < fMin) fMin = f[i];
        if (f[i] > fMax) fMax = f[i];
        if (ints[i] < iMin) iMin = ints[i];
        if (ints[i] > iMax) iMax = ints[i];
    }

    check("number min", gpuMin(value, n, a) == cpuMin);
    check("number max", gpuMax(value, n, a) == cpuMax);
    check("float min", gpuMin(floatValue, n, f) == fMin);
    check("float max", gpuMax(floatValue, n, f) == fMax);
    check("int min", gpuMin(intValue, n, ints) == iMin);
    check("int max", gpuMax(intValue, n, ints) == iMax);

    // a kernel that works its value out, over fewer threads than the GPU's slots
    const xs: number[] = [0.1, 0.9, 0.45, 0.5];
    const ys: number[] = [0.1, 0.5, 0.55, 0.5];
    check("nearest", gpuMin(distance, 4, xs, ys) == 0);
    check("farthest", gpuMax(distance, 4, xs, ys) == distance(0, xs, ys));

    // of none: Infinity and -Infinity, as Math.min() and Math.max()
    check("min of none", gpuMin(value, 0, a) == Infinity);
    check("max of none", gpuMax(value, 0, a) == -Infinity);

    // a NaN is the result
    const withNaN: number[] = [1, 2, NaN, 4];
    const nanMin = gpuMin(value, 4, withNaN);
    const nanMax = gpuMax(value, 4, withNaN);
    check("NaN", nanMin != nanMin && nanMax != nanMax);

    // -0 is less than 0
    const zeros: number[] = [0, -0, 0];
    check("-0", 1 / gpuMin(value, 3, zeros) == -Infinity && 1 / gpuMax(value, 3, zeros) == Infinity);

    // inside gpuBatch: each returns at once
    let batchMin: number = 0;
    let batchMax: number = 0;
    gpuBatch(() => {
        batchMin = gpuMin(value, n, a);
        batchMax = gpuMax(value, n, a);
    });
    check("batch " + batchMin + " " + batchMax, batchMin == cpuMin && batchMax == cpuMax);

    print(wrong == 0 ? "extremes: ok" : "extremes: wrong " + wrong);
}
