// npuRun's convolutions (grouped, depthwise, 1-D and 3-D too), pooling (1-D, 3-D and global too), batch normalization, reductions, reshapes, transposes, concatenations, slices, gathers, scatters, pads, resizes, top-k, layer and group norm, attention and GELU (docs/npu.md), each graph compared with the same computation on the CPU from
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
                     stride: int, pad: int, dilation: int, groups: int = 1): number[] {
    const oh = ((h + 2 * pad - dilation * (kh - 1) - 1) / stride | 0) + 1;
    const ow = ((w + 2 * pad - dilation * (kw - 1) - 1) / stride | 0) + 1;
    const out: number[] = [];
    for (let b = 0; b < n; b++)
        for (let q = 0; q < o; q++)
            for (let y = 0; y < oh; y++)
                for (let z = 0; z < ow; z++) {
                    let sum = 0.0;
                    // in groups: filter q sees the c / groups channels of its group
                    const per = c / groups | 0;
                    const group = (q / (o / groups | 0)) | 0;
                    for (let gc = 0; gc < per; gc++)
                        for (let i = 0; i < kh; i++)
                            for (let j = 0; j < kw; j++) {
                                const ch = group * per + gc;
                                const yy = y * stride - pad + i * dilation;
                                const zz = z * stride - pad + j * dilation;
                                if (yy >= 0 && yy < h && zz >= 0 && zz < w)
                                    sum += x[((b * c + ch) * h + yy) * w + zz] * f[((q * per + gc) * kh + i) * kw + j];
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

// resizing on the CPU, one axis at a time: x [outer, size, inner] -> [outer, to, inner]
function resizeAxis(x: number[], outer: int, size: int, inner: int, to: int, mode: string, align: boolean): number[] {
    const out: number[] = [];
    for (let o = 0; o < outer; o++)
        for (let d = 0; d < to; d++)
            for (let i = 0; i < inner; i++) {
                const at = (k: int) => x[(o * size + Math.min(Math.max(k, 0), size - 1)) * inner + i];
                if (mode == "nearest") {
                    out.push(at(Math.floor(d * size / to)));
                    continue;
                }

                let src = align ? (to == 1 ? 0 : d * (size - 1) / (to - 1)) : (to == 1 ? 0 : (d + 0.5) * size / to - 0.5);
                if (mode == "linear") {
                    src = Math.min(Math.max(src, 0), size - 1);
                    const low = Math.floor(src);
                    const t = src - low;
                    out.push(at(low) * (1 - t) + at(low + 1) * t);
                    continue;
                }

                // cubic, Keys' kernel with a = -0.75, the neighbours clamped to the edges
                const low = Math.floor(src);
                const t = src - low;
                const a = -0.75;
                const weight = (v: number) => {
                    const u = Math.abs(v);
                    return u <= 1 ? (a + 2) * u * u * u - (a + 3) * u * u + 1
                         : u < 2 ? a * u * u * u - 5 * a * u * u + 8 * a * u - 4 * a : 0;
                };
                let sum = 0.0;
                for (let k = -1; k <= 2; k++) sum += at(low + k) * weight(k - t);
                out.push(sum);
            }
    return out;
}

// erf, Abramowitz and Stegun 7.1.26 (error under 1.5e-7)
function erf(x: number): number {
    const sign = x < 0 ? -1 : 1;
    const a = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * a);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return sign * y;
}

// a 3-D convolution on the CPU: x [n, c, d, h, w], f [o, c / groups, kd, kh, kw], strides, pads and dilations per axis
function convolution3d(x: number[], f: number[], n: int, c: int, d: int, h: int, w: int, o: int, k: int,
                       strides: int[], pads: int[], groups: int): number[] {
    const sizes = [d, h, w];
    const outs: int[] = [];
    for (let a = 0; a < 3; a++) outs.push(((sizes[a] + 2 * pads[a] - (k - 1) - 1) / strides[a] | 0) + 1);
    const per = c / groups | 0;
    const out: number[] = [];
    for (let b = 0; b < n; b++)
        for (let q = 0; q < o; q++) {
            const group = (q / (o / groups | 0)) | 0;
            for (let z = 0; z < outs[0]; z++)
                for (let y = 0; y < outs[1]; y++)
                    for (let t = 0; t < outs[2]; t++) {
                        let sum = 0.0;
                        for (let gc = 0; gc < per; gc++)
                            for (let i = 0; i < k; i++)
                                for (let j = 0; j < k; j++)
                                    for (let l = 0; l < k; l++) {
                                        const zz = z * strides[0] - pads[0] + i;
                                        const yy = y * strides[1] - pads[1] + j;
                                        const tt = t * strides[2] - pads[2] + l;
                                        if (zz >= 0 && zz < d && yy >= 0 && yy < h && tt >= 0 && tt < w) {
                                            const ch = group * per + gc;
                                            sum += x[(((b * c + ch) * d + zz) * h + yy) * w + tt] *
                                                   f[(((q * per + gc) * k + i) * k + j) * k + l];
                                        }
                                    }
                        out.push(sum);
                    }
        }
    return out;
}

// a 3-D pooling on the CPU of x [n, c, d, h, w]: max or average (padding left out) over a k x k x k window
function pooling3d(x: number[], n: int, c: int, d: int, h: int, w: int, k: int, strides: int[], pads: int[],
                   max: boolean): number[] {
    const sizes = [d, h, w];
    const outs: int[] = [];
    for (let a = 0; a < 3; a++) outs.push(((sizes[a] + 2 * pads[a] - k) / strides[a] | 0) + 1);
    const out: number[] = [];
    for (let b = 0; b < n * c; b++)
        for (let z = 0; z < outs[0]; z++)
            for (let y = 0; y < outs[1]; y++)
                for (let t = 0; t < outs[2]; t++) {
                    let best = -1e30;
                    let sum = 0.0;
                    let count = 0;
                    for (let i = 0; i < k; i++)
                        for (let j = 0; j < k; j++)
                            for (let l = 0; l < k; l++) {
                                const zz = z * strides[0] - pads[0] + i;
                                const yy = y * strides[1] - pads[1] + j;
                                const tt = t * strides[2] - pads[2] + l;
                                if (zz >= 0 && zz < d && yy >= 0 && yy < h && tt >= 0 && tt < w) {
                                    const value = x[((b * d + zz) * h + yy) * w + tt];
                                    if (value > best) best = value;
                                    sum += value;
                                    count++;
                                }
                            }
                    out.push(max ? best : sum / count);
                }
    return out;
}

// a 1-D convolution on the CPU: x [n, c, l], f [o, c / groups, k]
function convolution1d(x: number[], f: number[], n: int, c: int, l: int, o: int, k: int, stride: int, pad: int,
                       dilation: int, groups: int): number[] {
    const out_l = ((l + 2 * pad - dilation * (k - 1) - 1) / stride | 0) + 1;
    const per = c / groups | 0;
    const out: number[] = [];
    for (let b = 0; b < n; b++)
        for (let q = 0; q < o; q++) {
            const group = (q / (o / groups | 0)) | 0;
            for (let t = 0; t < out_l; t++) {
                let sum = 0.0;
                for (let gc = 0; gc < per; gc++)
                    for (let i = 0; i < k; i++) {
                        const tt = t * stride - pad + i * dilation;
                        if (tt >= 0 && tt < l)
                            sum += x[(b * c + group * per + gc) * l + tt] * f[(q * per + gc) * k + i];
                    }
                out.push(sum);
            }
        }
    return out;
}

// a 1-D pooling on the CPU of x [n, c, l]: max or average (padding left out) over a window of k
function pooling1d(x: number[], n: int, c: int, l: int, k: int, stride: int, pad: int, max: boolean): number[] {
    const outL = ((l + 2 * pad - k) / stride | 0) + 1;
    const out: number[] = [];
    for (let row = 0; row < n * c; row++)
        for (let t = 0; t < outL; t++) {
            let best = -1e30;
            let sum = 0.0;
            let count = 0;
            for (let i = 0; i < k; i++) {
                const tt = t * stride - pad + i;
                if (tt >= 0 && tt < l) {
                    const value = x[row * l + tt];
                    if (value > best) best = value;
                    sum += value;
                    count++;
                }
            }
            out.push(max ? best : sum / count);
        }
    return out;
}

// a global pooling on the CPU: the max or the mean of each of rows blocks of size elements
function globalPooling(x: number[], rows: int, size: int, max: boolean): number[] {
    const out: number[] = [];
    for (let row = 0; row < rows; row++) {
        let best = -1e30;
        let sum = 0.0;
        for (let i = 0; i < size; i++) {
            const value = x[row * size + i];
            if (value > best) best = value;
            sum += value;
        }
        out.push(max ? best : sum / size);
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

    // depthwise: a 3 x 3 filter per channel; with a multiplier of 2 (6 filters, 2 a channel); grouped: 4 channels
    // in 2 groups by 6 filters, strides 2
    const dw = halvesOf(c * k * k, 14), dw2 = halvesOf(2 * c * k * k, 15);
    const depthwise = halvesOf(n * 2 * c * h * w, 0);
    npuRun(depthwise, (x, d) => npuDepthwiseConv2d(x, d, { pads: 1 }), [x, n, c, h, w], [dw, c, 1, k, k]);
    compare("depthwise conv", depthwise, convolution(xs, numbersOf(dw), n, c, h, w, c, k, k, 1, 1, 1, c));
    npuRun(depthwise, (x, d) => npuDepthwiseConv2d(x, d, { pads: 1 }), [x, n, c, h, w], [dw2, 2 * c, 1, k, k]);
    compare("depthwise conv, 2 filters a channel", depthwise, convolution(xs, numbersOf(dw2), n, c, h, w, 2 * c, k, k, 1, 1, 1, c));

    const x4 = halvesOf(n * 4 * h * w, 16), g6 = halvesOf(6 * 2 * k * k, 17);
    const inGroups = halvesOf(n * 6 * 4 * 4, 0);
    npuRun(inGroups, (x, g) => npuConv2d(x, g, { strides: 2, groups: 2 }), [x4, n, 4, h, w], [g6, 6, 2, k, k]);
    compare("conv in 2 groups, strides 2", inGroups, convolution(numbersOf(x4), numbersOf(g6), n, 4, h, w, 6, k, k, 2, 0, 1, 2));

    // 3-D convolutions of [1, 2, 4, 6, 6] (a volume of 2 channels): 3 filters of 3 x 3 x 3, pads 1; strides [1, 2, 2];
    // and in 2 groups by 4 filters
    const v3 = halvesOf(2 * 4 * 6 * 6, 18), f3 = halvesOf(3 * 2 * 27, 19), g3 = halvesOf(4 * 1 * 27, 20);
    const v3s = numbersOf(v3);
    const volume = halvesOf(4 * 4 * 6 * 6, 0);
    npuRun(volume, (v, f) => npuConv3d(v, f, { pads: 1 }), [v3, 1, 2, 4, 6, 6], [f3, 3, 2, 3, 3, 3]);
    compare("conv3d pads 1", volume, convolution3d(v3s, numbersOf(f3), 1, 2, 4, 6, 6, 3, 3, [1, 1, 1], [1, 1, 1], 1));
    npuRun(volume, (v, f) => npuConv3d(v, f, { strides: [1, 2, 2], pads: [0, 1, 1] }), [v3, 1, 2, 4, 6, 6], [f3, 3, 2, 3, 3, 3]);
    compare("conv3d strides [1, 2, 2]", volume, convolution3d(v3s, numbersOf(f3), 1, 2, 4, 6, 6, 3, 3, [1, 2, 2], [0, 1, 1], 1));
    npuRun(volume, (v, f) => npuConv3d(v, f, { strides: [2, 1, 1], pads: [1, 0, 0] }), [v3, 1, 2, 4, 6, 6], [f3, 3, 2, 3, 3, 3]);
    compare("conv3d strides [2, 1, 1] along depth", volume, convolution3d(v3s, numbersOf(f3), 1, 2, 4, 6, 6, 3, 3, [2, 1, 1], [1, 0, 0], 1));
    npuRun(volume, (v, g) => npuRelu(npuConv3d(v, g, { pads: 1, groups: 2 })), [v3, 1, 2, 4, 6, 6], [g3, 4, 1, 3, 3, 3]);
    const grouped3: number[] = [];
    for (const value of convolution3d(v3s, numbersOf(g3), 1, 2, 4, 6, 6, 4, 3, [1, 1, 1], [1, 1, 1], 2)) grouped3.push(Math.max(value, 0));
    compare("relu(conv3d in 2 groups)", volume, grouped3);

    // 3-D pooling of [1, 2, 4, 6, 6]: max 2 x 2 x 2; average 3 x 3 x 3, strides [1, 2, 2], pads 1
    const pooled3 = halvesOf(2 * 4 * 6 * 6, 0);
    npuRun(pooled3, (v) => npuMaxPool3d(v, { kernel: 2 }), [v3, 1, 2, 4, 6, 6]);
    compare("max pool 3d", pooled3, pooling3d(v3s, 1, 2, 4, 6, 6, 2, [2, 2, 2], [0, 0, 0], true));
    npuRun(pooled3, (v) => npuAvgPool3d(v, { kernel: 3, strides: [1, 2, 2], pads: 1 }), [v3, 1, 2, 4, 6, 6]);
    compare("average pool 3d", pooled3, pooling3d(v3s, 1, 2, 4, 6, 6, 3, [1, 2, 2], [1, 1, 1], false));
    npuRun(pooled3, (v, f) => npuMaxPool3d(npuRelu(npuConv3d(v, f, { pads: 1 })), { kernel: [1, 2, 2] }),
           [v3, 1, 2, 4, 6, 6], [f3, 3, 2, 3, 3, 3]);
    const convolved3: number[] = [];
    for (const value of convolution3d(v3s, numbersOf(f3), 1, 2, 4, 6, 6, 3, 3, [1, 1, 1], [1, 1, 1], 1)) convolved3.push(Math.max(value, 0));
    const pooledConv: number[] = [];
    for (let q = 0; q < 3; q++)
        for (let z = 0; z < 4; z++)
            for (let y = 0; y < 3; y++)
                for (let t = 0; t < 3; t++) {
                    let best = -1e30;
                    for (let j = 0; j < 2; j++)
                        for (let l = 0; l < 2; l++)
                            best = Math.max(best, convolved3[((q * 4 + z) * 6 + 2 * y + j) * 6 + 2 * t + l]);
                    pooledConv.push(best);
                }
    compare("max pool 3d [1, 2, 2] (relu(conv3d))", pooled3, pooledConv);

    // 1-D convolutions of [2, 4, 32] (sequences of 4 channels): 6 filters of 5, pads 2; strides 2 and dilations 3;
    // depthwise (groups 4, a filter a channel)
    const s1 = halvesOf(2 * 4 * 32, 21), f1 = halvesOf(6 * 4 * 5, 22), d1 = halvesOf(4 * 1 * 5, 23);
    const s1s = numbersOf(s1);
    const sequence = halvesOf(2 * 6 * 32, 0);
    npuRun(sequence, (x, f) => npuConv1d(x, f, { pads: 2 }), [s1, 2, 4, 32], [f1, 6, 4, 5]);
    compare("conv1d pads 2", sequence, convolution1d(s1s, numbersOf(f1), 2, 4, 32, 6, 5, 1, 2, 1, 1));
    npuRun(sequence, (x, f) => npuConv1d(x, f, { strides: 2, dilations: 3 }), [s1, 2, 4, 32], [f1, 6, 4, 5]);
    compare("conv1d strides 2 dilations 3", sequence, convolution1d(s1s, numbersOf(f1), 2, 4, 32, 6, 5, 2, 0, 3, 1));
    npuRun(sequence, (x, f) => npuConv1d(x, f, { pads: 2, groups: 4 }), [s1, 2, 4, 32], [d1, 4, 1, 5]);
    compare("conv1d depthwise (groups 4)", sequence, convolution1d(s1s, numbersOf(d1), 2, 4, 32, 4, 5, 1, 2, 1, 4));

    // 1-D pooling of [2, 4, 32]: max of 2; average of 3, stride 2, pads 1; max of 4 stride 2 of relu(conv1d)
    const pooled1 = halvesOf(2 * 6 * 32, 0);
    npuRun(pooled1, (x) => npuMaxPool1d(x, { kernel: 2 }), [s1, 2, 4, 32]);
    compare("max pool 1d", pooled1, pooling1d(s1s, 2, 4, 32, 2, 2, 0, true));
    npuRun(pooled1, (x) => npuAvgPool1d(x, { kernel: 3, strides: 2, pads: 1 }), [s1, 2, 4, 32]);
    compare("average pool 1d", pooled1, pooling1d(s1s, 2, 4, 32, 3, 2, 1, false));
    npuRun(pooled1, (x, f) => npuMaxPool1d(npuRelu(npuConv1d(x, f, { pads: 2 })), { kernel: 4, strides: 2 }),
           [s1, 2, 4, 32], [f1, 6, 4, 5]);
    const convolved1: number[] = [];
    for (const value of convolution1d(s1s, numbersOf(f1), 2, 4, 32, 6, 5, 1, 2, 1, 1)) convolved1.push(Math.max(value, 0));
    compare("max pool 1d (relu(conv1d))", pooled1, pooling1d(convolved1, 2, 6, 32, 4, 2, 0, true));

    // global pooling: the mean of [n, c, h, w], the max of a volume [1, 2, 4, 6, 6] and of sequences [2, 4, 32]
    const globals = halvesOf(8, 0);
    npuRun(globals, (x) => npuGlobalAvgPool(x), [x, n, c, h, w]);
    compare("global average pool", globals, globalPooling(xs, n * c, h * w, false));
    npuRun(globals, (v) => npuGlobalMaxPool(v), [v3, 1, 2, 4, 6, 6]);
    compare("global max pool 3d", globals, globalPooling(v3s, 2, 4 * 6 * 6, true));
    npuRun(globals, (x) => npuGlobalMaxPool(x), [s1, 2, 4, 32]);
    compare("global max pool 1d", globals, globalPooling(s1s, 8, 32, true));

    const imageMeans = halvesOf(n * c, 0);
    npuRun(imageMeans, (x) => npuMean(x, [-2, -1], true), [x, n, c, h, w]);
    compare("mean over [-2, -1] kept", imageMeans, globalPooling(xs, n * c, h * w, false));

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

    // reductions over several axes: the sum of all as [0, 1]; the max over [0, 2] of 2 x 3 x 5; the mean of each
    // channel's image of [n, c, h, w] over [-2, -1], kept ([n, c, 1, 1])
    npuRun(total, (m) => npuSum(m, [0, 1]), [m, rows, cols]);
    compare("sum over [0, 1]", total, [all]);
    npuRun(r, (m) => npuReduceMax(m, [0, 2]), [m, 2, 3, cols]);
    const maxes: number[] = [];
    for (let i = 0; i < 3; i++) {
        let top = -1e9;
        for (let a = 0; a < 2; a++)
            for (let j = 0; j < cols; j++) top = Math.max(top, ms[(a * 3 + i) * cols + j]);
        maxes.push(top);
    }
    compare("max over [0, 2] of 2 x 3 x 5", r, maxes);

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

    // transposes and reshapes: m [6, 5]
    const t = halvesOf(rows * cols, 0);
    npuRun(t, (m) => npuTranspose(m), [m, rows, cols]);
    const transposed: number[] = [];
    for (let j = 0; j < cols; j++) for (let i = 0; i < rows; i++) transposed.push(ms[i * cols + j]);
    compare("transpose", t, transposed);

    // [6, 5] as [2, 3, 5], axes (2, 0, 1): t[c][a][b] = m[(a * 3 + b) * 5 + c]
    npuRun(t, (m) => npuTranspose(npuReshape(m, [2, -1, 5]), [2, 0, 1]), [m, rows, cols]);
    const moved: number[] = [];
    for (let c2 = 0; c2 < cols; c2++) for (let a = 0; a < 2; a++) for (let b2 = 0; b2 < 3; b2++) moved.push(ms[(a * 3 + b2) * cols + c2]);
    compare("transpose(reshape [2, -1, 5], [2, 0, 1])", t, moved);

    // a matrix product by the transpose: m . m^T through npuTranspose, [6, 6]
    const g = halvesOf(rows * rows, 0);
    npuRun(g, (m) => npuMatMul(m, npuTranspose(m)), [m, rows, cols]);
    const gram: number[] = [];
    for (let i = 0; i < rows; i++)
        for (let j = 0; j < rows; j++) {
            let s2 = 0.0;
            for (let q = 0; q < cols; q++) s2 += ms[i * cols + q] * ms[j * cols + q];
            gram.push(s2);
        }
    compare("m . transpose(m)", g, gram);

    // a convolution's output flattened per image, [n, o * h * w], then a mean per image
    const flat = halvesOf(n, 0);
    npuRun(flat, (x, f) => npuMean(npuReshape(npuConv2d(x, f, { pads: 1 }), [2, -1])), [x, n, c, h, w], [f, o, c, k, k]);
    const perImage: number[] = [];
    for (let q = 0; q < n; q++) {
        let s3 = 0.0;
        for (let i = 0; i < o * h * w; i++) s3 += plain[q * o * h * w + i];
        perImage.push(s3 / (o * h * w));
    }
    compare("mean(reshape(conv, [n, -1]))", flat, perImage);

    // concatenations and slices of m [6, 5]
    const joined = halvesOf(rows * cols * 3, 0);
    npuRun(joined, (m) => npuConcat([m, m * 2, -m], 1), [m, rows, cols]);
    const sideBySide: number[] = [];
    for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) sideBySide.push(ms[i * cols + j]);
        for (let j = 0; j < cols; j++) sideBySide.push(ms[i * cols + j] * 2);
        for (let j = 0; j < cols; j++) sideBySide.push(-ms[i * cols + j]);
    }
    compare("concat([m, 2m, -m], 1)", joined, sideBySide);

    npuRun(joined, (m) => npuConcat([m, npuSlice(m, 0, 1, 3)]), [m, rows, cols]);
    const stacked: number[] = [];
    for (let i = 0; i < rows * cols; i++) stacked.push(ms[i]);
    for (let i = cols; i < 3 * cols; i++) stacked.push(ms[i]);
    compare("concat([m, slice(m, 0, 1, 3)])", joined, stacked);

    // every second column from 1, and the last two rows
    const sliced = halvesOf(rows * cols, 0);
    npuRun(sliced, (m) => npuSlice(m, 1, 1, 5, 2), [m, rows, cols]);
    const everySecond: number[] = [];
    for (let i = 0; i < rows; i++) for (let j = 1; j < cols; j += 2) everySecond.push(ms[i * cols + j]);
    compare("slice(m, 1, 1, 5, 2)", sliced, everySecond);

    npuRun(sliced, (m) => npuSlice(m, 0, -2), [m, rows, cols]);
    const lastRows: number[] = [];
    for (let i = (rows - 2) * cols; i < rows * cols; i++) lastRows.push(ms[i]);
    compare("slice(m, 0, -2)", sliced, lastRows);

    // gathers: rows 4, 0, 4, -1 of m (an embedding lookup), and column 2 (a number index drops the axis)
    const ids: f16[] = [4, 0, 4, -1];
    const picked = halvesOf(4 * cols, 0);
    npuRun(picked, (m, ids) => npuGather(m, ids), [m, rows, cols], [ids, 4]);
    const rowsPicked: number[] = [];
    for (const id of [4, 0, 4, rows - 1]) for (let j = 0; j < cols; j++) rowsPicked.push(ms[id * cols + j]);
    compare("gather rows [4, 0, 4, -1]", picked, rowsPicked);

    npuRun(picked, (m) => npuGather(m, 2, 1), [m, rows, cols]);
    const column: number[] = [];
    for (let i = 0; i < rows; i++) column.push(ms[i * cols + 2]);
    compare("gather column 2", picked, column);

    // pads of m: 1 of 0.5 all round; reflect 2 columns each side; edge 1 row before
    const padded = halvesOf((rows + 2) * (cols + 4), 0);
    npuRun(padded, (m) => npuPad(m, 1, { value: 0.5 }), [m, rows, cols]);
    const framed: number[] = [];
    for (let i = -1; i <= rows; i++)
        for (let j = -1; j <= cols; j++) framed.push(i < 0 || i >= rows || j < 0 || j >= cols ? 0.5 : ms[i * cols + j]);
    compare("pad 1, value 0.5", padded, framed);

    npuRun(padded, (m) => npuPad(m, [[1, 0], [2, 2]], { mode: "reflect" }), [m, rows, cols]);
    const reflected: number[] = [];
    for (let i = -1; i < rows; i++)
        for (let j = -2; j < cols + 2; j++) {
            const ri = i < 0 ? -i : i;
            const rj = j < 0 ? -j : j >= cols ? 2 * (cols - 1) - j : j;
            reflected.push(ms[ri * cols + rj]);
        }
    compare("pad [[1, 0], [2, 2]] reflect", padded, reflected);

    npuRun(padded, (m) => npuPad(m, [[1, 0], [0, 0]], { mode: "edge" }), [m, rows, cols]);
    const edged: number[] = [];
    for (let i = -1; i < rows; i++) for (let j = 0; j < cols; j++) edged.push(ms[(i < 0 ? 0 : i) * cols + j]);
    compare("pad [[1, 0], [0, 0]] edge", padded, edged);

    // resizes: x [2, 3, 9, 9] nearest x2; m [6, 5] to [9, 7] linear, cubic, and linear with corners aligned
    const big = halvesOf(n * c * 18 * 18, 0);
    npuRun(big, (x) => npuResize(x, 2), [x, n, c, h, w]);
    compare("resize x2 nearest", big, resizeAxis(resizeAxis(xs, n * c, h, w, 18, "nearest", false), n * c * 18, w, 1, 18, "nearest", false));

    const r2 = halvesOf(9 * 7, 0);
    for (const mode of ["linear", "cubic"]) {
        if (mode == "linear") npuRun(r2, (m) => npuResize(m, [9, 7], { mode: "linear" }), [m, rows, cols]);
        else npuRun(r2, (m) => npuResize(m, [9, 7], { mode: "cubic" }), [m, rows, cols]);
        compare("resize [9, 7] " + mode, r2, resizeAxis(resizeAxis(ms, 1, rows, cols, 9, mode, false), 9, cols, 1, 7, mode, false));
    }

    npuRun(r2, (m) => npuResize(m, [9, 7], { mode: "linear", alignCorners: true }), [m, rows, cols]);
    compare("resize [9, 7] linear aligned", r2, resizeAxis(resizeAxis(ms, 1, rows, cols, 9, "linear", true), 9, cols, 1, 7, "linear", true));

    // scatters: rows 4 and 1 of m replaced; columns 0 and 3 replaced
    const rowUpdates = halvesOf(2 * cols, 9), columnUpdates = halvesOf(rows * 2, 11);
    const ru = numbersOf(rowUpdates), cu = numbersOf(columnUpdates);
    const at2: f16[] = [4, 1], at3: f16[] = [0, 3];
    const scattered = halvesOf(rows * cols, 0);
    npuRun(scattered, (m, i, u) => npuScatter(m, i, u), [m, rows, cols], [at2, 2], [rowUpdates, 2, cols]);
    const rowsReplaced: number[] = [];
    for (let i = 0; i < rows; i++)
        for (let j = 0; j < cols; j++) rowsReplaced.push(i == 4 ? ru[j] : i == 1 ? ru[cols + j] : ms[i * cols + j]);
    compare("scatter rows [4, 1]", scattered, rowsReplaced);

    npuRun(scattered, (m, i, u) => npuScatter(m, i, u, 1), [m, rows, cols], [at3, 2], [columnUpdates, rows, 2]);
    const columnsReplaced: number[] = [];
    for (let i = 0; i < rows; i++)
        for (let j = 0; j < cols; j++) columnsReplaced.push(j == 0 ? cu[i * 2] : j == 3 ? cu[i * 2 + 1] : ms[i * cols + j]);
    compare("scatter columns [0, 3] along 1", scattered, columnsReplaced);

    // top-k of each row of 6 x 8 distinct values: the 3 largest and their indices, the 2 smallest
    const wide = 8;
    const d: f16[] = [];
    for (let i = 0; i < rows * wide; i++) {
        const v: number = ((i * 7 + 3) % 31) / 31.0 - 0.5;
        d.push(v as f16);
    }
    const ds = numbersOf(d);
    const top = halvesOf(rows * 3, 0);
    const topValues: number[] = [], topIndices: number[] = [], bottomValues: number[] = [];
    for (let i = 0; i < rows; i++) {
        const order: int[] = [];
        for (let j = 0; j < wide; j++) order.push(j);
        // the comparator's sign only: a fraction such as 0.1 would be taken as 0 (equal) by an int[]'s sort
        order.sort((a: int, b: int) => ds[i * wide + b] > ds[i * wide + a] ? 1 : ds[i * wide + b] < ds[i * wide + a] ? -1 : 0);
        for (let t = 0; t < 3; t++) {
            topValues.push(ds[i * wide + order[t]]);
            topIndices.push(order[t]);
        }
        for (let t = 0; t < 2; t++) bottomValues.push(ds[i * wide + order[wide - 1 - t]]);
    }
    npuRun(top, (d) => npuTopK(d, 3), [d, rows, wide]);
    compare("top 3 of each row", top, topValues);
    npuRun(top, (d) => npuTopKIndices(d, 3), [d, rows, wide]);
    compare("top 3 indices of each row", top, topIndices);
    npuRun(top, (d) => npuTopK(d, 2, { axis: 1, largest: false }), [d, rows, wide]);
    compare("bottom 2 of each row", top, bottomValues);

    // npuLayerNorm of each row of m, with gamma and beta [cols]
    const lg = halvesOf(cols, 12), lb = halvesOf(cols, 4);
    const lgs = numbersOf(lg), lbs = numbersOf(lb);
    npuRun(r, (m, g, b) => npuLayerNorm(m, g, b, 0.001), [m, rows, cols], [lg, cols], [lb, cols]);
    const layered: number[] = [];
    for (let i = 0; i < rows; i++) {
        let mean = 0.0;
        for (let j = 0; j < cols; j++) mean += ms[i * cols + j];
        mean /= cols;
        let variance = 0.0;
        for (let j = 0; j < cols; j++) variance += (ms[i * cols + j] - mean) ** 2;
        variance /= cols;
        for (let j = 0; j < cols; j++)
            layered.push((ms[i * cols + j] - mean) / Math.sqrt(variance + 0.001) * lgs[j] + lbs[j]);
    }
    compare("npuLayerNorm(m, g, b)", r, layered);

    // attention: a batch of 2, 4 queries, 6 keys, d 8, dv 5; plain and causal
    const B = 2, L = 4, S = 6, D = 8, DV = 5;
    const q = halvesOf(B * L * D, 1), kk = halvesOf(B * S * D, 2), vv = halvesOf(B * S * DV, 3);
    const qs = numbersOf(q), ks = numbersOf(kk), vs2 = numbersOf(vv);
    const attended = halvesOf(B * L * DV, 0);
    for (const causal of [false, true]) {
        if (causal) npuRun(attended, (q, k, v) => npuAttention(q, k, v, { causal: true }), [q, B, L, D], [kk, B, S, D], [vv, B, S, DV]);
        else npuRun(attended, (q, k, v) => npuAttention(q, k, v), [q, B, L, D], [kk, B, S, D], [vv, B, S, DV]);
        const expected: number[] = [];
        for (let b = 0; b < B; b++)
            for (let i = 0; i < L; i++) {
                const scores: number[] = [];
                let top = -1e9;
                for (let j = 0; j < S; j++) {
                    let dot = 0.0;
                    for (let e = 0; e < D; e++) dot += qs[(b * L + i) * D + e] * ks[(b * S + j) * D + e];
                    const score = causal && j > i ? -1e9 : dot / Math.sqrt(D);
                    scores.push(score);
                    top = Math.max(top, score);
                }
                let total = 0.0;
                for (let j = 0; j < S; j++) {
                    scores[j] = Math.exp(scores[j] - top);
                    total += scores[j];
                }
                for (let e = 0; e < DV; e++) {
                    let sum = 0.0;
                    for (let j = 0; j < S; j++) sum += scores[j] / total * vs2[(b * S + j) * DV + e];
                    expected.push(sum);
                }
            }
        compare(causal ? "attention causal" : "attention", attended, expected);
    }

    // GELU, exact and tanh's, of 3 * m (values -1.5 to 1.5)
    npuRun(r, (m) => npuGelu(m * 3), [m, rows, cols]);
    const gelus: number[] = [], geluTanhs: number[] = [];
    for (let i = 0; i < rows * cols; i++) {
        const v = ms[i] * 3;
        gelus.push(0.5 * v * (1 + erf(v / Math.SQRT2)));
        geluTanhs.push(0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v))));
    }
    compare("gelu(3m)", r, gelus);
    npuRun(r, (m) => npuGelu(m * 3, { approximate: "tanh" }), [m, rows, cols]);
    compare("gelu(3m) tanh", r, geluTanhs);

    // group norm of [2, 4, 3, 3] in 2 groups, with gamma and beta [4]
    const gx = halvesOf(2 * 4 * 3 * 3, 13), gg = halvesOf(4, 6), gb = halvesOf(4, 7);
    const gxs = numbersOf(gx), ggs = numbersOf(gg), gbs = numbersOf(gb);
    const gy = halvesOf(2 * 4 * 3 * 3, 0);
    npuRun(gy, (x, g, b) => npuGroupNorm(x, 2, g, b, 0.001), [gx, 2, 4, 3, 3], [gg, 4], [gb, 4]);
    const grouped: number[] = [];
    for (let im = 0; im < 2; im++)
        for (let grp = 0; grp < 2; grp++) {
            const first = (im * 4 + grp * 2) * 9;
            let mean = 0.0;
            for (let e = 0; e < 18; e++) mean += gxs[first + e];
            mean /= 18;
            let variance = 0.0;
            for (let e = 0; e < 18; e++) variance += (gxs[first + e] - mean) ** 2;
            variance /= 18;
            for (let e = 0; e < 18; e++) {
                const ch = grp * 2 + ((e / 9) | 0);
                grouped.push((gxs[first + e] - mean) / Math.sqrt(variance + 0.001) * ggs[ch] + gbs[ch]);
            }
        }
    compare("group norm 2 groups", gy, grouped);

    print(failed == 0 ? "all ok" : "FAILED");
    if (failed != 0) throw "npuRun failed";
}
