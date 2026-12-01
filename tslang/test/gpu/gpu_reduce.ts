// gpuReduce (docs/gpu.md): the sum of what a kernel returns for each index, added up on the GPU, checked against the
// same sum on the CPU. The values are whole numbers, so a float sum is exact in any order. Needs a GPU and its
// driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles it).
//
//   tslang --emit=exe gpu_reduce.ts -o gpu_reduce.exe     (or tslang --emit=jit gpu_reduce.ts)

@kernel
function dot(i: int, a: number[], b: number[]): number {
    return a[i] * b[i];
}

@kernel
function floatSum(i: int, a: float[]): float {
    return a[i];
}

// how many are above the limit
@kernel
function countAbove(i: int, a: number[], limit: number): int {
    return a[i] > limit ? 1 : 0;
}

// a kernel gpuLaunch runs and gpuReduce adds up
@kernel
function scale(i: int, a: number[], s: number): number {
    a[i] = a[i] * s;
    return a[i];
}

function main() {
    const n = 3000017;
    const a: number[] = [];
    const b: number[] = [];
    const f: float[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i % 1000);
        b.push(i % 7 - 3);
        f.push(i % 10);
    }

    let cpuDot: number = 0;
    let cpuFloat: number = 0;
    let cpuAbove = 0;
    for (let i = 0; i < n; i++) {
        cpuDot += dot(i, a, b);
        cpuFloat += a[i] % 10;
        if (a[i] > 500) cpuAbove++;
    }

    const gpuDot = gpuReduce(dot, n, a, b);
    const gpuFloat = gpuReduce(floatSum, n, f);
    const gpuAbove = gpuReduce(countAbove, n, a, 500);
    print("dot", gpuDot, cpuDot, "float", gpuFloat, cpuFloat, "above", gpuAbove, cpuAbove);
    assert(gpuDot == cpuDot && gpuFloat == cpuFloat && gpuAbove == cpuAbove);

    // nothing to add up, and fewer indices than threads
    assert(gpuReduce(dot, 0, a, b) == 0, "an empty sum is 0");
    assert(gpuReduce(dot, 5, a, b) == 0 * -3 + 1 * -2 + 2 * -1 + 0 + 4 * 1, "five");

    // in a batch: each sum is the call's own, at once, while the array stays on the GPU
    const small: number[] = [1, 2, 3, 4];
    const sums: number[] = [];
    gpuBatch(() => {
        for (let step = 0; step < 3; step++) {
            gpuLaunch(scale, 4, small, 2);
            sums.push(gpuReduce(dot, 4, small, small));
        }
    });
    print("batch", sums, small);
    assert(sums[0] == 4 * 30 && sums[1] == 16 * 30 && sums[2] == 64 * 30, "a sum per call");
    assert(small[0] == 8 && small[3] == 32, "the array back after the batch");

    // the same kernel launched and added up
    const c: number[] = [1, 1, 1];
    assert(gpuReduce(scale, 3, c, 5) == 15 && c[0] == 5, "a reduce writes the arrays as a launch does");

    // inside a try
    let inTry: number = 0;
    try {
        inTry = gpuReduce(dot, 4, [1, 2, 3, 4] as number[], [1, 1, 1, 1] as number[]);
    } catch (e) {
        inTry = -1;
    }
    assert(inTry == 10, "inside try");

    print("reduce: ok");
}
