function main() {
    const a: number[] = [1];
    const b: float[] = [1];
    const c: float[] = [0];
    gpuMatMul(c, a, b, 1, 1, 1);
}
