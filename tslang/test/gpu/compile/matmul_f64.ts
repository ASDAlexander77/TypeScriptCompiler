// gpuMatMul of numbers: c = a·b and c += aᵀ·b (the f64 kernels)
function main() {
    const m = 65;
    const n = 63;
    const k = 129;
    const a: number[] = [];
    const b: number[] = [];
    const c: number[] = [];
    a.length = m * k;
    b.length = k * n;
    c.length = m * n;
    gpuMatMul(c, a, b, m, n, k);
    gpuMatMul(c, a, b, m, n, k, { transposeA: true, accumulate: true });
}
