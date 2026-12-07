// gpuMatMul inside an arrow (gpuBatch's, gpuTime's) on GpuArrays the arrow captures: a training loop's shape
function main() {
    const n = 64;
    const host: float[] = [];
    host.length = n * n;
    const a = gpuArray(host);
    const b = gpuArray(host);
    const c = gpuArray<float>(n * n);
    gpuBatch(() => {
        for (let step = 0; step < 3; step++) {
            gpuMatMul(c, a, b, n, n, n);
            gpuMatMul(c, a, b, n, n, n, { transposeA: true, accumulate: true });
        }
    });
}
