// npuMatMul's speed (docs/npu.md): n x n x n products of f16 on the NPU, warm (the graph compiled or loaded by the
// first), against gpuMatMul's float products on the GPU in the same program (on Intel, both through Level Zero: run
// with TSLANG_GPU=level-zero to compare the integrated GPU).
//
//   tslang --emit=exe npu_matmul_bench.ts -o npu_matmul_bench.exe
function halvesOf(n: int): f16[] {
    const result: f16[] = [];
    for (let i = 0; i < n; i++) {
        const v: number = ((i * 7) % 13) / 13.0 - 0.5;
        result.push(v as f16);
    }
    return result;
}

function floatsOf(n: int): float[] {
    const result: float[] = [];
    for (let i = 0; i < n; i++) result.push(((i * 7) % 13) / 13.0 - 0.5);
    return result;
}

function benchGpu(n: int, reps: int) {
    const a = gpuArray(floatsOf(n * n));
    const b = gpuArray(floatsOf(n * n));
    const c = gpuArray<float>(n * n);
    gpuMatMul(c, a, b, n, n, n);
    gpuSync();
    const ms = gpuTime(() => { for (let r = 0; r < reps; r++) gpuMatMul(c, a, b, n, n, n); }) / reps;
    print(`gpu float n=${n}: ${ms.toFixed(3)} ms, ${(2.0 * n * n * n / ms / 1e9).toFixed(2)} TFLOPS`);
}

function benchNpu(n: int, reps: int) {
    const a = halvesOf(n * n);
    const b = halvesOf(n * n);
    const c: f16[] = halvesOf(n * n);
    const first = Date.now();
    npuMatMul(c, a, b, n, n, n);
    const firstMs = Date.now() - first;
    const start = Date.now();
    for (let r = 0; r < reps; r++) npuMatMul(c, a, b, n, n, n);
    const ms = (Date.now() - start) / reps;
    print(`npu f16   n=${n}: ${ms.toFixed(3)} ms, ${(2.0 * n * n * n / ms / 1e9).toFixed(2)} TFLOPS (first ${firstMs} ms, copies included)`);
}

function main() {
    for (const n of [1024, 2048]) {
        benchGpu(n, 10);
        benchNpu(n, 10);
    }
}
