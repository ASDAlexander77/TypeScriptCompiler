function main() {
    const a: float[] = [1];
    const b: float[] = [1];
    const c: float[] = [0];
    const options = { transposeA: true };
    gpuMatMul(c, a, b, 1, 1, 1, options);
}
