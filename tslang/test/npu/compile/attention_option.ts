// npuAttention's options are causal and scale
function main() {
    const x: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (q, k, v) => npuAttention(q, k, v, { heads: 2 }), [x, 4, 8], [x, 6, 8], [x, 6, 5]);
}
