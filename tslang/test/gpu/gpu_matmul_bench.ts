// gpuMatMul's speed: n x n x n products of floats and of numbers in GpuArrays (no copies), warm, timed with
// gpuTime over a number of products. With TSLANG_GPU_PROFILE=summary the kernel's own time is printed too.
//
//   tslang --emit=exe gpu_matmul_bench.ts -o gpu_matmul_bench.exe
function floatsOf(n: int): float[] {
    const result: float[] = [];
    for (let i = 0; i < n; i++) result.push(((i * 7) % 13) / 13.0 - 0.5);
    return result;
}

function numbersOf(n: int): number[] {
    const result: number[] = [];
    for (let i = 0; i < n; i++) result.push(((i * 7) % 13) / 13.0 - 0.5);
    return result;
}

function benchFloats(n: int, reps: int) {
    const a = gpuArray(floatsOf(n * n));
    const b = gpuArray(floatsOf(n * n));
    const c = gpuArray<float>(n * n);
    gpuMatMul(c, a, b, n, n, n);
    gpuMatMul(c, a, b, n, n, n, { transposeB: true });
    gpuMatMul(c, a, b, n, n, n, { transposeA: true });
    gpuSync();
    const nn = gpuTime(() => { for (let r = 0; r < reps; r++) gpuMatMul(c, a, b, n, n, n); }) / reps;
    const nt = gpuTime(() => { for (let r = 0; r < reps; r++) gpuMatMul(c, a, b, n, n, n, { transposeB: true }); }) / reps;
    const tn = gpuTime(() => { for (let r = 0; r < reps; r++) gpuMatMul(c, a, b, n, n, n, { transposeA: true }); }) / reps;
    const flops = 2.0 * n * n * n;
    print(`float  n=${n}: a·b ${(flops / nn / 1e9).toFixed(2)} TFLOPS, a·bT ${(flops / nt / 1e9).toFixed(2)}, aT·b ${(flops / tn / 1e9).toFixed(2)}`);
}

function benchNumbers(n: int, reps: int) {
    const a = gpuArray(numbersOf(n * n));
    const b = gpuArray(numbersOf(n * n));
    const c = gpuArray<number>(n * n);
    gpuMatMul(c, a, b, n, n, n);
    gpuSync();
    const nn = gpuTime(() => { for (let r = 0; r < reps; r++) gpuMatMul(c, a, b, n, n, n); }) / reps;
    print(`number n=${n}: a·b ${(2.0 * n * n * n / nn / 1e9).toFixed(2)} TFLOPS`);
}

// a batch of m rows through an n x n layer (a·b and a·bT: b as weights in either layout); every tile is an edge tile
function benchBatch(m: int, n: int, reps: int) {
    const a = gpuArray(floatsOf(m * n));
    const b = gpuArray(floatsOf(n * n));
    const c = gpuArray<float>(m * n);
    gpuMatMul(c, a, b, m, n, n);
    gpuMatMul(c, a, b, m, n, n, { transposeB: true });
    gpuSync();
    const nn = gpuTime(() => { for (let r = 0; r < reps; r++) gpuMatMul(c, a, b, m, n, n); }) / reps;
    const nt = gpuTime(() => { for (let r = 0; r < reps; r++) gpuMatMul(c, a, b, m, n, n, { transposeB: true }); }) / reps;
    const flops = 2.0 * m * n * n;
    print(`float  ${m}x${n}x${n}: a·b ${(flops / nn / 1e9).toFixed(3)} TFLOPS (${(nn * 1000).toFixed(1)} us), a·bT ${(flops / nt / 1e9).toFixed(3)} (${(nt * 1000).toFixed(1)} us)`);
}

function main() {
    benchBatch(1, 4096, 50);
    benchBatch(32, 1024, 50);
    benchBatch(32, 4096, 20);
    benchFloats(1024, 50);
    benchFloats(4096, 10);
    benchNumbers(1024, 10);
    benchNumbers(4096, 2);
}
