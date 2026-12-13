// npuMatMul's arrays are f16[]: a float[] is not narrowed without being asked
function main() {
    const a: float[] = [];
    const b: float[] = [];
    const c: float[] = [];
    npuMatMul(c, a, b, 2, 3, 4);
}
