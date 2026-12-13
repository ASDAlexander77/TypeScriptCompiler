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
}
