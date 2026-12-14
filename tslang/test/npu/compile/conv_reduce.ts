// npuRun's convolutions, pooling, batch normalization and reductions (docs/npu.md) compiled, not run (no NPU on CI): their program tokens
function main() {
    const x: f16[] = [];
    const f: f16[] = [];
    const b: f16[] = [];
    const y: f16[] = [];
    npuRun(y, (x, f, b) => npuRelu(npuConv2d(x, f, { strides: 2, pads: [1, 0], dilations: 1 }) + b),
           [x, 1, 3, 8, 8], [f, 4, 3, 3, 3], [b, 4, 1, 1]);
    npuRun(y, (m) => m - npuMean(m, -1, true) + npuSum(m, 0) * npuReduceMax(m) / npuReduceMin(m, 1, false),
           [x, 4, 5]);
    npuRun(y, (x) => npuAvgPool(npuMaxPool(x, { kernel: 2 }), { kernel: [3, 2], strides: 1, pads: [1, 0] }),
           [x, 1, 3, 8, 8]);
    npuRun(y, (x, g, b, m, v) => npuBatchNorm(x, g, b, m, v) + npuBatchNorm(x, g, b, m, v, 0.5),
           [x, 2, 3, 4, 4], [f, 3], [b, 3], [y, 3], [y, 3]);
    npuRun(y, (m) => npuTranspose(npuReshape(m, [2, -1, 5]), [2, 0, 1]) + npuTranspose(npuReshape(m, [5, 6])),
           [x, 6, 5]);
    npuRun(y, (a, b) => npuConcat([a, npuSlice(b, -1, 1, -1, 2), a * 2], -1) + npuConcat([a]), [x, 2, 3], [x, 2, 7]);
    npuRun(y, (m, i) => npuPad(npuGather(m, i, -1), [[1, 0], [2, 3]], { mode: "constant", value: -1.5 }) +
                        npuPad(npuGather(m, 2), 1, { mode: "symmetric" }), [x, 4, 5], [y, 2]);
    npuRun(y, (x) => npuResize(x, 0.5) + npuResize(npuResize(x, [4, 4], { mode: "cubic" }), [8, 8], { mode: "linear", alignCorners: true }),
           [x, 1, 3, 8, 8]);
    npuRun(y, (m, i, u) => npuScatter(m, i, u, -1) + npuTopK(m, 5) * npuTopKIndices(m, 5, { axis: 1, largest: false }),
           [x, 4, 5], [y, 1], [b, 4, 1]);
    npuRun(y, (q, k, v, g) => npuLayerNorm(npuAttention(q, k, v, { causal: true, scale: 0.25 }), g, g, 0.001) +
                              npuLayerNorm(npuAttention(q, k, v)), [x, 2, 4, 8], [x, 2, 6, 8], [x, 2, 6, 5], [y, 5]);
    npuRun(y, (x, g, b) => npuGelu(npuGroupNorm(x, 2, g, b)) + npuGelu(npuGroupNorm(x, 4, 0.01), { approximate: "tanh" }),
           [x, 2, 4, 3, 3], [f, 4], [b, 4]);
    npuRun(y, (x, d, g) => npuDepthwiseConv2d(x, d, { pads: 1 }) + npuConv2d(x, g, { strides: 2, groups: 2 }),
           [x, 1, 4, 8, 8], [f, 4, 1, 3, 3], [b, 4, 2, 3, 3]);
    npuRun(y, (v, f, g) => npuConv3d(v, f, { strides: [1, 2, 2], pads: 1 }) + npuConv3d(v, g, { dilations: 2, groups: 2 }),
           [x, 1, 2, 8, 8, 8], [f, 4, 2, 3, 3, 3], [b, 4, 1, 3, 3, 3]);
    npuRun(y, (v) => npuMaxPool3d(v, { kernel: [1, 2, 2] }) + npuAvgPool3d(v, { kernel: 3, strides: 1, pads: 1 }),
           [x, 1, 2, 8, 8, 8]);
    npuRun(y, (x, f, g) => npuConv1d(x, f, { strides: 2, pads: 1 }) + npuConv1d(x, g, { dilations: 2, groups: 2 }),
           [x, 1, 4, 16], [f, 4, 4, 3], [b, 4, 2, 3]);
    npuRun(y, (x) => npuMaxPool1d(x, { kernel: 2 }) + npuAvgPool1d(x, { kernel: 3, strides: 2, pads: 1 }), [x, 1, 4, 16]);
    npuRun(y, (x) => npuGlobalMaxPool(x) + npuGlobalAvgPool(x), [x, 1, 4, 8, 8]);
    npuRun(y, (x) => npuSum(x, [0, -1]) + npuReduceMax(x, [1, 2], true), [x, 1, 4, 8, 8]);
}
