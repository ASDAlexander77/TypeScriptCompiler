// npuRun (docs/npu.md) compiled, not run (no NPU on CI): each arrow is the runtime's program, then its inputs
function main() {
    const x: f16[] = [];
    const w: f16[] = [];
    const b: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (x, w, b) => Math.max(npuMatMul(x, w, { transposeB: true }) + b, 0), [x, 2, 3], [w, 4, 3], [b, 4]);
    npuRun(y, (a) => { return npuSoftmax(-a * 2.5) ** 2; }, [x, 6]);
    npuRun(y, (a, c) => Math.min(Math.sqrt(Math.abs(a)), npuSigmoid(c), 1) / Math.pow(a, 3), [x, 2, 3], [w, 3]);
    npuRun([y, y], (a) => [npuSum(a), npuReduceMax(a, 0)], [x, 2, 3]);
}
