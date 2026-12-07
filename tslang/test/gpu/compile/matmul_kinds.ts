// gpuMatMul's copies: c is copied back from the GPU, a and b are not (they are only read): their launch kinds have
// GpuRuntime.c's GPU_ARRAY_READ_ONLY (0x10000), c's does not
function main() {
    const n = 64;
    const a: float[] = [];
    const b: float[] = [];
    const c: float[] = [];
    a.length = n * n;
    b.length = n * n;
    c.length = n * n;
    gpuMatMul(c, a, b, n, n, n);
    const x: number[] = [];
    const y: number[] = [];
    const z: number[] = [];
    x.length = n * n;
    y.length = n * n;
    z.length = n * n;
    gpuMatMul(z, x, y, n, n, n);
}
