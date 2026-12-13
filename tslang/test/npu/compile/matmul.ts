// npuMatMul (docs/npu.md) compiled, not run (no NPU on CI): each form is a call of the runtime's
// __tslang_npu_matmul(c, a, b, m, n, k, form) after the snippet's checks
function main() {
    const a: f16[] = [];
    const b: f16[] = [];
    const c: f16[] = [];
    npuMatMul(c, a, b, 2, 3, 4);
    npuMatMul(c, a, b, 2, 3, 4, { transposeB: true });
    npuMatMul(c, a, b, 2, 3, 4, { transposeA: true, transposeB: false });
}
