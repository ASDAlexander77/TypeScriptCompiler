// npuRun's convolutions, pooling, batch normalization and reductions (docs/npu.md), each graph compared with the same computation on the CPU from
// the same f16 inputs. The NPU computes in f16: the check allows 1% of the largest |value| plus 0.004. Needs an NPU:
// run by hand (test/npu/CMakeLists.txt compiles it only).
function halvesOf(n: int, seed: int): f16[] {
    const result: f16[] = [];
    for (let i = 0; i < n; i++) {
        const v: number = ((i * 7 + seed) % 13) / 13.0 - 0.5;
        result.push(v as f16);
    }
    return result;
}

function numbersOf(a: f16[]): number[] {
    const result: number[] = [];
    for (let i = 0; i < a.length; i++) {
        const v: number = a[i];
        result.push(v);
    }
    return result;
}

let failed = 0;

function compare(name: string, got: f16[], expected: number[]) {
    let largest = 0.0;
    for (let i = 0; i < expected.length; i++) if (Math.abs(expected[i]) > largest) largest = Math.abs(expected[i]);
    let worst = 0.0;
    for (let i = 0; i < expected.length; i++) {
        const v: number = got[i];
        const error = Math.abs(v - expected[i]);
        if (error > worst) worst = error;
    }

    const allowed = largest * 0.01 + 0.004;
    const ok = worst <= allowed;
    print(name, ok ? "ok" : "WRONG", worst, allowed);
    if (!ok) failed++;
}

// a 2-D convolution on the CPU: x [n, c, h, w], f [o, c, kh, kw]
function convolution(x: number[], f: number[], n: int, c: int, h: int, w: int, o: int, kh: int, kw: int,
                     stride: int, pad: int, dilation: int): number[] {
    const oh = ((h + 2 * pad - dilation * (kh - 1) - 1) / stride | 0) + 1;
    const ow = ((w + 2 * pad - dilation * (kw - 1) - 1) / stride | 0) + 1;
    const out: number[] = [];
    for (let b = 0; b < n; b++)
        for (let q = 0; q < o; q++)
            for (let y = 0; y < oh; y++)
                for (let z = 0; z < ow; z++) {
                    let sum = 0.0;
                    for (let ch = 0; ch < c; ch++)
                        for (let i = 0; i < kh; i++)
                            for (let j = 0; j < kw; j++) {
                                const yy = y * stride - pad + i * dilation;
                                const zz = z * stride - pad + j * dilation;
                                if (yy >= 0 && yy < h && zz >= 0 && zz < w)
                                    sum += x[((b * c + ch) * h + yy) * w + zz] * f[((q * c + ch) * kh + i) * kw + j];
                            }
                    out.push(sum);
                }
    return out;
}

// pooling on the CPU: x [n, c, h, w], a k x k window every s, p added on each side; max, or the average of the
// window's elements in the input (pads left out)
function pooling(x: number[], n: int, c: int, h: int, w: int, k: int, s: int, p: int, max: boolean): number[] {
    const oh = ((h + 2 * p - k) / s | 0) + 1;
    const ow = ((w + 2 * p - k) / s | 0) + 1;
    const out: number[] = [];
    for (let b = 0; b < n * c; b++)
        for (let y = 0; y < oh; y++)
            for (let z = 0; z < ow; z++) {
                let best = -1e9;
                let sum = 0.0;
                let count = 0;
                for (let i = 0; i < k; i++)
                    for (let j = 0; j < k; j++) {
                        const yy = y * s - p + i;
                        const zz = z * s - p + j;
                        if (yy >= 0 && yy < h && zz >= 0 && zz < w) {
                            const v = x[(b * h + yy) * w + zz];
                            best = Math.max(best, v);
                            sum += v;
                            count++;
                        }
                    }
                out.push(max ? best : sum / count);
            }
    return out;
}

function main() {
    // convolutions: 2 images of 3 channels 9 x 9, 4 filters 3 x 3
    const n = 2, c = 3, h = 9, w = 9, o = 4, k = 3;
    const x = halvesOf(n * c * h * w, 1), f = halvesOf(o * c * k * k, 5), b = halvesOf(o, 3);
    const xs = numbersOf(x), fs = numbersOf(f), bs = numbersOf(b);
    const out = halvesOf(n * o * h * w, 0);

    npuRun(out, (x, f) => npuConv2d(x, f), [x, n, c, h, w], [f, o, c, k, k]);
    compare("conv", out, convolution(xs, fs, n, c, h, w, o, k, k, 1, 0, 1));

    npuRun(out, (x, f) => npuConv2d(x, f, { strides: 2, pads: 1 }), [x, n, c, h, w], [f, o, c, k, k]);
    compare("conv strides 2 pads 1", out, convolution(xs, fs, n, c, h, w, o, k, k, 2, 1, 1));

    npuRun(out, (x, f) => npuConv2d(x, f, { dilations: [2, 2], pads: [2, 2] }), [x, n, c, h, w], [f, o, c, k, k]);
    compare("conv dilations 2 pads 2", out, convolution(xs, fs, n, c, h, w, o, k, k, 1, 2, 2));

    // a convolution layer: relu(conv(x, f, pads 1) + b), b one per output channel ([o, 1, 1] broadcast)
    npuRun(out, (x, f, b) => npuRelu(npuConv2d(x, f, { pads: 1 }) + b), [x, n, c, h, w], [f, o, c, k, k], [b, o, 1, 1]);
    const plain = convolution(xs, fs, n, c, h, w, o, k, k, 1, 1, 1);
    const layer: number[] = [];
    for (let i = 0; i < plain.length; i++) layer.push(Math.max(plain[i] + bs[((i / (h * w)) | 0) % o], 0));
    compare("relu(conv + b)", out, layer);

    // pooling: 2 x 2 max every 2; 3 x 3 average every 2, padded by 1; a convolution block, conv -> relu -> max pool
    const pooled = halvesOf(n * c * h * w, 0);
    npuRun(pooled, (x) => npuMaxPool(x, { kernel: 2 }), [x, n, c, h, w]);
    compare("max pool 2", pooled, pooling(xs, n, c, h, w, 2, 2, 0, true));

    npuRun(pooled, (x) => npuAvgPool(x, { kernel: 3, strides: 2, pads: 1 }), [x, n, c, h, w]);
    compare("average pool 3 strides 2 pads 1", pooled, pooling(xs, n, c, h, w, 3, 2, 1, false));

    npuRun(pooled, (x, f, b) => npuMaxPool(npuRelu(npuConv2d(x, f, { pads: 1 }) + b), { kernel: [3, 3], strides: [3, 3] }),
           [x, n, c, h, w], [f, o, c, k, k], [b, o, 1, 1]);
    compare("max pool(relu(conv + b))", pooled, pooling(layer, n, o, h, w, 3, 3, 0, true));

    // batch normalization per output channel of a convolution, then relu: gamma, beta, mean, variance [o]
    const gamma = halvesOf(o, 6), beta = halvesOf(o, 8), mean = halvesOf(o, 10), variance: f16[] = [];
    for (let q = 0; q < o; q++) variance.push((0.5 + q * 0.25) as f16);
    const gs = numbersOf(gamma), be = numbersOf(beta), mn = numbersOf(mean), vs = numbersOf(variance);
    npuRun(out, (x, f, g, b, m, v) => npuRelu(npuBatchNorm(npuConv2d(x, f, { pads: 1 }), g, b, m, v, 0.001)),
           [x, n, c, h, w], [f, o, c, k, k], [gamma, o], [beta, o], [mean, o], [variance, o]);
    const normalized: number[] = [];
    for (let i = 0; i < plain.length; i++) {
        const q = ((i / (h * w)) | 0) % o;
        normalized.push(Math.max((plain[i] - mn[q]) / Math.sqrt(vs[q] + 0.001) * gs[q] + be[q], 0));
    }
    compare("relu(batch norm(conv))", out, normalized);

    // reductions of a 6 x 5 matrix
    const rows = 6, cols = 5;
    const m = halvesOf(rows * cols, 2);
    const ms = numbersOf(m);
    const r = halvesOf(rows * cols, 0);

    npuRun(r, (m) => npuSum(m), [m, rows, cols]);
    const sums: number[] = [];
    for (let i = 0; i < rows; i++) {
        let s = 0.0;
        for (let j = 0; j < cols; j++) s += ms[i * cols + j];
        sums.push(s);
    }
    compare("sum of rows", r, sums);

    npuRun(r, (m) => npuMean(m, 0), [m, rows, cols]);
    const means: number[] = [];
    for (let j = 0; j < cols; j++) {
        let s = 0.0;
        for (let i = 0; i < rows; i++) s += ms[i * cols + j];
        means.push(s / rows);
    }
    compare("mean of columns", r, means);

    npuRun(r, (m) => m - npuReduceMax(m, -1, true), [m, rows, cols]);
    const shifted: number[] = [];
    for (let i = 0; i < rows; i++) {
        let top = -1e9;
        for (let j = 0; j < cols; j++) top = Math.max(top, ms[i * cols + j]);
        for (let j = 0; j < cols; j++) shifted.push(ms[i * cols + j] - top);
    }
    compare("m - max of its row", r, shifted);

    npuRun(r, (m) => npuReduceMin(m, 1), [m, 2, 3, cols]);
    const mins: number[] = [];
    for (let a = 0; a < 2; a++)
        for (let j = 0; j < cols; j++) {
            let low = 1e9;
            for (let i = 0; i < 3; i++) low = Math.min(low, ms[(a * 3 + i) * cols + j]);
            mins.push(low);
        }
    compare("min along axis 1 of 2 x 3 x 5", r, mins);

    // a sum of everything: a number, the result one element
    const total = halvesOf(1, 0);
    npuRun(total, (m) => npuSum(npuSum(m)), [m, rows, cols]);
    let all = 0.0;
    for (let i = 0; i < rows * cols; i++) all += ms[i];
    compare("sum of all", total, [all]);

    // layer normalization of each row
    npuRun(r, (m) => (m - npuMean(m, -1, true)) / Math.sqrt(npuMean((m - npuMean(m, -1, true)) ** 2, -1, true) + 0.00001),
           [m, rows, cols]);
    const normal: number[] = [];
    for (let i = 0; i < rows; i++) {
        let mean = 0.0;
        for (let j = 0; j < cols; j++) mean += ms[i * cols + j];
        mean /= cols;
        let variance = 0.0;
        for (let j = 0; j < cols; j++) variance += (ms[i * cols + j] - mean) ** 2;
        variance /= cols;
        for (let j = 0; j < cols; j++) normal.push((ms[i * cols + j] - mean) / Math.sqrt(variance + 0.00001));
    }
    compare("layer norm", r, normal);

    print(failed == 0 ? "all ok" : "FAILED");
    if (failed != 0) throw "npuRun failed";
}
