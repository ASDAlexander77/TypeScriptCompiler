function main() {
    const a: float[] = [1];
    const b: float[] = [1];
    const c: float[] = [0];
    gpuMatMul(c, a, b, 1, 1, 1, { transposeA: true, transposeB: true });
}
