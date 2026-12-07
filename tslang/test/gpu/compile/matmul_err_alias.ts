function main() {
    const a: float[] = [1];
    const b: float[] = [1];
    gpuMatMul(a, a, b, 1, 1, 1);
}
