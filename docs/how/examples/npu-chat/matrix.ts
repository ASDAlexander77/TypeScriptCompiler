// A matrix of weights on the GPU, as f32, f16 or ggml's Q4_0, and its products: y = x wᵀ, a row of y for each token.
// f32's are gpuMatMul's; the others are kernels here. In Q4_0 every 32 weights of a row share a scale, and each is 4
// bits: (n - 8) * scale, a fifth of f32's bytes with its scale in f32. A block's 16 bytes are 4 ints: byte j has weight
// j in its low half and weight j + 16 in its high one.

import { Weights } from "./weights";


// 8 weights times their numbers of x, all read before the first is used, so the GPU's memory is waited for once
function products(a: float, b: float, c: float, d: float, e: float, f: float, g: float, h: float, x: float[],
    at: int): float {
    const p: float = x[at], q: float = x[at + 1], r: float = x[at + 2], s: float = x[at + 3];
    const t: float = x[at + 4], u: float = x[at + 5], v: float = x[at + 6], w: float = x[at + 7];
    return a * p + b * q + c * r + d * s + e * t + f * u + g * v + h * w;
}

// a warp is a number of y, a row of the weights: its lanes read neighbours. n - the numbers of y - is given, as the
// last block's warps may be past them
@kernel
function halfOne(i: int, y: float[], x: float[], w: f16[], outs: int, columns: int, add: int) {
    const row = i >> 5, lane = i & 31;
    let sum: float = 0;
    if (row < outs) {
        const from = row * columns;
        for (let c = lane * 8; c < columns; c += 256) {
            const a: float = w[from + c], b: float = w[from + c + 1], d: float = w[from + c + 2];
            const e: float = w[from + c + 3], f: float = w[from + c + 4], g: float = w[from + c + 5];
            const h: float = w[from + c + 6], k: float = w[from + c + 7];
            sum += products(a, b, d, e, f, g, h, k, x, c);
        }
    }
    for (let d = 16; d > 0; d = d >> 1) sum += gpuShuffleDown(sum, d);
    if (lane == 0 && row < outs) y[row] = add != 0 ? y[row] + sum : sum;
}

// the same for 8 tokens at once
@kernel
function halfMany(i: int, group: int, y: float[], x: float[], w: f16[], outs: int, columns: int, add: int, tokens: int) {
    const row = i >> 5, lane = i & 31;
    const sums = gpuLocal<float>(8);
    for (let t = 0; t < 8; t++) sums[t] = 0;
    if (row < outs) {
        const from = row * columns;
        for (let c = lane * 8; c < columns; c += 256) {
            const a: float = w[from + c], b: float = w[from + c + 1], d: float = w[from + c + 2];
            const e: float = w[from + c + 3], f: float = w[from + c + 4], g: float = w[from + c + 5];
            const h: float = w[from + c + 6], k: float = w[from + c + 7];
            for (let t = 0; t < 8; t++) {
                const at = (group * 8 + t) * columns + c;
                if (group * 8 + t < tokens) sums[t] += products(a, b, d, e, f, g, h, k, x, at);
            }
        }
    }
    for (let t = 0; t < 8; t++) {
        let sum: float = sums[t];
        for (let d = 16; d > 0; d = d >> 1) sum += gpuShuffleDown(sum, d);
        const to = (group * 8 + t) * outs + row;
        if (lane == 0 && row < outs && group * 8 + t < tokens) y[to] = add != 0 ? y[to] + sum : sum;
    }
}

// an int's 8 weights (from the low bits: 0, 16, 1, 17, 2, 18, 3, 19 of the block, or 4 on) times their numbers of x
function eight(v: int, x: float[], at: int): float {
    let part: float = 0;
    part += ((v & 15) - 8) as float * x[at];
    part += (((v >> 8) & 15) - 8) as float * x[at + 1];
    part += (((v >> 16) & 15) - 8) as float * x[at + 2];
    part += (((v >> 24) & 15) - 8) as float * x[at + 3];
    part += (((v >> 4) & 15) - 8) as float * x[at + 16];
    part += (((v >> 12) & 15) - 8) as float * x[at + 17];
    part += (((v >> 20) & 15) - 8) as float * x[at + 18];
    part += (((v >> 28) & 15) - 8) as float * x[at + 19];
    return part;
}

@kernel
function fourBitsOne(i: int, y: float[], x: float[], bits: int[], scales: float[], outs: int, columns: int, add: int) {
    const row = i >> 5, lane = i & 31, ints = columns >> 3;
    let sum: float = 0;
    if (row < outs) {
        const from = row * ints;
        for (let w = lane; w < ints; w += 32) {
            // (the scale with the weights: read after the sum, it is waited for again)
            const v = bits[from + w], scale: float = scales[(from + w) >> 2];
            sum += eight(v, x, ((w >> 2) << 5) + ((w & 3) << 2)) * scale;
        }
    }
    for (let d = 16; d > 0; d = d >> 1) sum += gpuShuffleDown(sum, d);
    if (lane == 0 && row < outs) y[row] = add != 0 ? y[row] + sum : sum;
}

@kernel
function fourBitsMany(i: int, group: int, y: float[], x: float[], bits: int[], scales: float[], outs: int, columns: int,
    add: int, tokens: int) {
    const row = i >> 5, lane = i & 31, ints = columns >> 3;
    const sums = gpuLocal<float>(8);
    for (let t = 0; t < 8; t++) sums[t] = 0;
    if (row < outs) {
        const from = row * ints;
        for (let w = lane; w < ints; w += 32) {
            const v = bits[from + w], c = ((w >> 2) << 5) + ((w & 3) << 2);
            const scale: float = scales[(from + w) >> 2];
            for (let t = 0; t < 8; t++)
                if (group * 8 + t < tokens) sums[t] += eight(v, x, (group * 8 + t) * columns + c) * scale;
        }
    }
    for (let t = 0; t < 8; t++) {
        let sum: float = sums[t];
        for (let d = 16; d > 0; d = d >> 1) sum += gpuShuffleDown(sum, d);
        const to = (group * 8 + t) * outs + row;
        if (lane == 0 && row < outs && group * 8 + t < tokens) y[to] = add != 0 ? y[to] + sum : sum;
    }
}

// rows of the matrix as numbers: a token's word
@kernel
function wordsOf(c: int, row: int, y: float[], words: float[], tokens: int[], columns: int) {
    y[row * columns + c] = words[tokens[row] * columns + c];
}

@kernel
function wordsOfHalf(c: int, row: int, y: float[], words: f16[], tokens: int[], columns: int) {
    y[row * columns + c] = words[tokens[row] * columns + c];
}

@kernel
function wordsOfFourBits(c: int, row: int, y: float[], bits: int[], scales: float[], tokens: int[], columns: int) {
    const block = (tokens[row] * columns + c) >> 5, j = c & 31;
    const v = bits[block * 4 + ((j & 15) >> 2)];
    y[row * columns + c] = (((v >> (((j & 3) << 3) + ((j >> 4) << 2))) & 15) - 8) as float * scales[block];
}

@kernel
function lanes(i: int, size: int[]) {
    size[i] = gpuWarpSize();
}

// the kernels above take a warp for a row, of 32 threads: an Intel GPU's have 16, and would give parts of the sums
function needs32Lanes() {
    const size: int[] = [0];
    gpuLaunch(lanes, 1, size);
    if (size[0] != 32) {
        print("weights in f16 or q4_0 need a GPU with warps of 32 threads, and this one's have", size[0]);
        process.exit(1);
    }
}

export class Matrix {
    private f32s: GpuArray<float>;
    private f16s: GpuArray<f16>;
    private bits: GpuArray<int>;
    private scales: GpuArray<float>;
    bytes: number = 0;

    // rows one array after another, of `columns` numbers; kind "f32", "f16" or "q4_0"
    constructor(w: Weights, names: string[], private columns: int, private kind: string) {
        if (kind != "f32") needs32Lanes();
        const all: f32[][] = [];
        let n = 0;
        for (const name of names) {
            const part = w.single(name);
            n += part.length;
            all.push(part);
        }
        const none: f32[] = [0], noHalf: f16[] = [0], noBits: int[] = [0];
        const numbers: f32[] = kind == "f32" ? [] : none, halves: f16[] = kind == "f16" ? [] : noHalf;
        const bits: int[] = kind == "q4_0" ? [] : noBits, scales: f32[] = kind == "q4_0" ? [] : none;
        if (kind == "f32") { numbers.length = n; this.bytes = n * 4.0; }
        else if (kind == "f16") { halves.length = n; this.bytes = n * 2.0; }
        else { bits.length = n >> 3; scales.length = n >> 5; this.bytes = n * 0.625; }
        let at = 0;
        for (const part of all) {
            if (kind == "f32") for (let i = 0; i < part.length; i++) numbers[at + i] = part[i];
            else if (kind == "f16") for (let i = 0; i < part.length; i++) halves[at + i] = <f16>part[i];
            else for (let b = 0; b < part.length; b += 32) packed(part, b, bits, scales, (at + b) >> 5);
            at += part.length;
        }
        this.f32s = gpuArray(numbers);
        this.f16s = gpuArray(halves);
        this.bits = gpuArray(bits);
        this.scales = gpuArray(scales);
    }

    // y = x wᵀ, or y += it: x of `tokens` rows, y of as many, each of `outs` numbers
    multiply(y: GpuArray<float>, x: GpuArray<float>, tokens: int, outs: int, add: boolean) {
        const columns = this.columns, plus = add ? 1 : 0;
        if (this.kind == "f32") {
            if (add) gpuMatMul(y, x, this.f32s, tokens, outs, columns, { transposeB: true, accumulate: true });
            else gpuMatMul(y, x, this.f32s, tokens, outs, columns, { transposeB: true });
        } else if (this.kind == "f16") {
            if (tokens == 1) gpuLaunch(halfOne, outs * 32, y, x, this.f16s, outs, columns, plus);
            else gpuLaunch(halfMany, [outs * 32, (tokens + 7) >> 3], y, x, this.f16s, outs, columns, plus, tokens);
        } else {
            if (tokens == 1) gpuLaunch(fourBitsOne, outs * 32, y, x, this.bits, this.scales, outs, columns, plus);
            else gpuLaunch(fourBitsMany, [outs * 32, (tokens + 7) >> 3], y, x, this.bits, this.scales, outs, columns, plus, tokens);
        }
    }

    pick(y: GpuArray<float>, tokens: GpuArray<int>, rows: int) {
        const columns = this.columns;
        if (this.kind == "f32") gpuLaunch(wordsOf, [columns, rows], y, this.f32s, tokens, columns);
        else if (this.kind == "f16") gpuLaunch(wordsOfHalf, [columns, rows], y, this.f16s, tokens, columns);
        else gpuLaunch(wordsOfFourBits, [columns, rows], y, this.bits, this.scales, tokens, columns);
    }
}

// 32 numbers from x[at] on, as ggml packs them: the one farthest from 0 becomes -8
export function packed(x: f32[], at: int, bits: int[], scales: f32[], block: int) {
    let far: f32 = 0;
    for (let j = 0; j < 32; j++) if (Math.abs(x[at + j]) > Math.abs(far)) far = x[at + j];
    const scale = <f32>(far / -8.0), inverse = <f32>(scale != 0 ? 1.0 / scale : 0);
    scales[block] = scale;
    for (let k = 0; k < 4; k++) {
        let v = 0;
        for (let j = 0; j < 4; j++) {
            const low = Math.min(15, <f32>(x[at + k * 4 + j] * inverse + 8.5) as int);
            const high = Math.min(15, <f32>(x[at + k * 4 + j + 16] * inverse + 8.5) as int);
            v = v | ((low | (high << 4)) << (j * 8));
        }
        bits[block * 4 + k] = v;
    }
}
