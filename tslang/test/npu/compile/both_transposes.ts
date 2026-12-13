// npuMatMul takes transposeA or transposeB, not both
function main() {
    const a: f16[] = [];
    const b: f16[] = [];
    const c: f16[] = [];
    npuMatMul(c, a, b, 2, 3, 4, { transposeA: true, transposeB: true });
}
