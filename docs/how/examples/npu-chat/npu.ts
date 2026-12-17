// SmolLM2-135M on the NPU (model.ts is the same on the CPU): 32 tokens of a prompt at once, and then one at a time. A
// layer is one graph, which the NPU's compiler makes once: the 30 differ in their weights alone, and those are inputs,
// each an NpuArray: in memory the NPU reads itself, not copied at every call.
// The keys and values of the tokens before are kept here, and a mask hides the places none has yet.

import { width, inner, layers, heads, groups, size, vocab } from "./model";
import { Weights } from "./weights";

export const places = 255; // tokens before this one, at most

const half = 32; // of a head: its first and last numbers are turned by each other
// (names: an npuRun with a size computed in its call is not joined with the ones beside it)
const all = places + 1;
const qHalf = heads * half;
const kvHalf = groups * half;
const kvWidth = groups * size;
export const many = 32; // tokens read at once
const manyAll = places + many;
const manyRows = heads / groups * many; // a group's heads, each of them all the tokens

function zeros(n: int): f16[] {
    const r: f16[] = [];
    r.length = n;
    return r;
}

// the first or the last half of every head's rows of w
function halves(w: f16[], count: int, last: int): f16[] {
    const r = zeros(count * half * width);
    for (let h = 0; h < count; h++) {
        const from = (h * size + last * half) * width, to = h * half * width;
        for (let i = 0; i < half * width; i++) r[to + i] = w[from + i];
    }
    return r;
}

class NpuLayer {
    norm1: NpuArray;
    q1: NpuArray;
    q2: NpuArray;
    k1: NpuArray;
    k2: NpuArray;
    v: NpuArray;
    o: NpuArray;
    norm2: NpuArray;
    gate: NpuArray;
    up: NpuArray;
    down: NpuArray;
    keys = zeros(groups * places * size);
    values = zeros(groups * places * size);

    constructor(w: Weights, i: int) {
        const at = "model.layers." + i + ".";
        const q = w.half(at + "self_attn.q_proj.weight"), k = w.half(at + "self_attn.k_proj.weight");
        this.q1 = npuArray(halves(q, heads, 0));
        this.q2 = npuArray(halves(q, heads, 1));
        this.k1 = npuArray(halves(k, groups, 0));
        this.k2 = npuArray(halves(k, groups, 1));
        this.norm1 = npuArray(w.half(at + "input_layernorm.weight"));
        this.v = npuArray(w.half(at + "self_attn.v_proj.weight"));
        this.o = npuArray(w.half(at + "self_attn.o_proj.weight"));
        this.norm2 = npuArray(w.half(at + "post_attention_layernorm.weight"));
        this.gate = npuArray(w.half(at + "mlp.gate_proj.weight"));
        this.up = npuArray(w.half(at + "mlp.up_proj.weight"));
        this.down = npuArray(w.half(at + "mlp.down_proj.weight"));
    }
}

// the cosines and sines that turn a token's pairs of numbers by its place
function turns(cos: f16[], sin: f16[], at: int, count: int, place: int) {
    for (let i = 0; i < count; i++) {
        const angle = place * Math.pow(100000, -(i % half) / 32.0);
        cos[at + i] = <f16>Math.cos(angle);
        sin[at + i] = <f16>Math.sin(angle);
    }
}

export class NpuModel {
    private embedding: f16[];
    private words: NpuArray; // the same, which the NPU reads
    private norm: NpuArray;
    private layer: NpuLayer[] = [];
    private x = zeros(width);
    private n = zeros(width);
    private q = zeros(heads * size);
    private k = zeros(groups * size);
    private v = zeros(groups * size);
    private mask = zeros(places + 1);
    private cos = zeros(heads * half);
    private sin = zeros(heads * half);
    logits = zeros(vocab);

    // the same for many tokens
    private xs = zeros(many * width);
    private ns = zeros(many * width);
    private qs = zeros(many * heads * size);
    private ks = zeros(many * groups * size);
    private vs = zeros(many * groups * size);
    private masks = zeros(manyRows * manyAll);
    private cosQ = zeros(many * qHalf);
    private sinQ = zeros(many * qHalf);
    private cosK = zeros(many * kvHalf);
    private sinK = zeros(many * kvHalf);

    constructor(w: Weights) {
        this.embedding = w.half("model.embed_tokens.weight");
        this.words = npuArray(this.embedding);
        this.norm = npuArray(w.half("model.norm.weight"));
        for (let i = 0; i < layers; i++) this.layer.push(new NpuLayer(w, i));
        for (let i = 0; i < places; i++) this.mask[i] = -10000;
    }

    // the token at this place: logits is then how likely each token is to come next
    run(token: int, place: int) {
        const x = this.x, n = this.n, q = this.q, k = this.k, v = this.v, mask = this.mask, cos = this.cos, sin = this.sin;
        for (let i = 0; i < width; i++) x[i] = this.embedding[token * width + i];
        turns(cos, sin, 0, qHalf, place);

        for (const l of this.layer) {
            // (locals: calls one after another that name their arrays so run as one graph)
            const norm1 = l.norm1, q1 = l.q1, q2 = l.q2, k1 = l.k1, k2 = l.k2, vs = l.v, o = l.o;
            const norm2 = l.norm2, gate = l.gate, up = l.up, down = l.down, keys = l.keys, values = l.values;
            // numbers here reach 26000, whose squares an f16 does not hold: the row by its largest first, and by 64
            // before that (a division is by the reciprocal, 0 for a divisor over 16384)
            npuRun(n, (x, w) => (x / 64) / npuReduceMax(Math.abs(x / 64), 1, true) /
                Math.sqrt(npuMean(((x / 64) / npuReduceMax(Math.abs(x / 64), 1, true)) ** 2, 1, true)) * w,
                [x, 1, width], [norm1, width]);
            npuRun(k, (n, a, b, cos, sin) => npuConcat([
                npuReshape(npuMatMul(n, a, { transposeB: true }) * cos - npuMatMul(n, b, { transposeB: true }) * sin, [3, 1, 32]),
                npuReshape(npuMatMul(n, b, { transposeB: true }) * cos + npuMatMul(n, a, { transposeB: true }) * sin, [3, 1, 32])], 2),
                [n, 1, width], [k1, kvHalf, width], [k2, kvHalf, width],
                [cos, 1, kvHalf], [sin, 1, kvHalf]);
            npuRun(v, (n, w) => npuMatMul(n, w, { transposeB: true }), [n, 1, width], [vs, kvWidth, width]);
            npuRun(q, (n, a, b, cos, sin) => npuConcat([
                npuReshape(npuMatMul(n, a, { transposeB: true }) * cos - npuMatMul(n, b, { transposeB: true }) * sin, [3, 3, 32]),
                npuReshape(npuMatMul(n, b, { transposeB: true }) * cos + npuMatMul(n, a, { transposeB: true }) * sin, [3, 3, 32])], 2),
                [n, 1, width], [q1, qHalf, width], [q2, qHalf, width],
                [cos, 1, qHalf], [sin, 1, qHalf]);
            npuRun(x, (x, q, keys, k, mask, values, v, o) => x + npuMatMul(npuReshape(npuMatMul(
                npuSoftmax(npuMatMul(q, npuConcat([keys, k], 1), { transposeB: true }) / 8 + mask),
                npuConcat([values, v], 1)), [1, 576]), o, { transposeB: true }),
                [x, 1, width], [q, groups, 3, size], [keys, groups, places, size], [k, groups, 1, size],
                [mask, 1, all], [values, groups, places, size], [v, groups, 1, size], [o, width, width]);
            npuRun(n, (x, w) => (x / 64) / npuReduceMax(Math.abs(x / 64), 1, true) /
                Math.sqrt(npuMean(((x / 64) / npuReduceMax(Math.abs(x / 64), 1, true)) ** 2, 1, true)) * w,
                [x, 1, width], [norm2, width]);
            npuRun(x, (x, n, gate, up, down) => x + npuMatMul(npuMatMul(n, gate, { transposeB: true }) *
                npuSigmoid(npuMatMul(n, gate, { transposeB: true })) * npuMatMul(n, up, { transposeB: true }), down, { transposeB: true }),
                [x, 1, width], [n, 1, width], [gate, inner, width], [up, inner, width], [down, width, inner]);

            for (let g = 0; g < groups; g++)
                for (let i = 0; i < size; i++) {
                    keys[(g * places + place) * size + i] = k[g * size + i];
                    values[(g * places + place) * size + i] = v[g * size + i];
                }
        }
        mask[place] = 0;
        this.ended();
    }

    // up to 32 tokens from this place on, which are in the prompt: logits is for the last of them
    read(tokens: int[], from: int, count: int, place: int) {
        const x = this.xs, n = this.ns, q = this.qs, k = this.ks, v = this.vs, mask = this.masks;
        const cosQ = this.cosQ, sinQ = this.sinQ, cosK = this.cosK, sinK = this.sinK;
        for (let t = 0; t < many; t++) {
            // (past the last: the first token again, which no other sees)
            const at = (t < count ? tokens[from + t] : tokens[from]) * width;
            for (let i = 0; i < width; i++) x[t * width + i] = this.embedding[at + i];
            turns(cosQ, sinQ, t * qHalf, qHalf, place + t);
            turns(cosK, sinK, t * kvHalf, kvHalf, place + t);
        }
        for (let r = 0; r < manyRows; r++) {
            for (let i = 0; i < places; i++) mask[r * manyAll + i] = i < place ? 0 : -10000;
            for (let i = 0; i < many; i++) mask[r * manyAll + places + i] = i <= r % many ? 0 : -10000;
        }

        for (const l of this.layer) {
            const norm1 = l.norm1, q1 = l.q1, q2 = l.q2, k1 = l.k1, k2 = l.k2, vs = l.v, o = l.o;
            const norm2 = l.norm2, gate = l.gate, up = l.up, down = l.down, keys = l.keys, values = l.values;
            npuRun(n, (x, w) => (x / 64) / npuReduceMax(Math.abs(x / 64), 1, true) /
                Math.sqrt(npuMean(((x / 64) / npuReduceMax(Math.abs(x / 64), 1, true)) ** 2, 1, true)) * w,
                [x, many, width], [norm1, width]);
            // [32, 96] to 3 groups of [32, 32]
            npuRun(k, (n, a, b, cos, sin) => npuConcat([
                npuTranspose(npuReshape(npuMatMul(n, a, { transposeB: true }) * cos - npuMatMul(n, b, { transposeB: true }) * sin,
                    [32, 3, 32]), [1, 0, 2]),
                npuTranspose(npuReshape(npuMatMul(n, b, { transposeB: true }) * cos + npuMatMul(n, a, { transposeB: true }) * sin,
                    [32, 3, 32]), [1, 0, 2])], 2),
                [n, many, width], [k1, kvHalf, width], [k2, kvHalf, width], [cosK, many, kvHalf], [sinK, many, kvHalf]);
            npuRun(v, (n, w) => npuTranspose(npuReshape(npuMatMul(n, w, { transposeB: true }), [32, 3, 64]), [1, 0, 2]),
                [n, many, width], [vs, kvWidth, width]);
            // 9 heads of [32, 64], which are 3 groups of [96, 64]
            npuRun(q, (n, a, b, cos, sin) => npuConcat([
                npuReshape(npuTranspose(npuReshape(npuMatMul(n, a, { transposeB: true }) * cos -
                    npuMatMul(n, b, { transposeB: true }) * sin, [32, 9, 32]), [1, 0, 2]), [3, 96, 32]),
                npuReshape(npuTranspose(npuReshape(npuMatMul(n, b, { transposeB: true }) * cos +
                    npuMatMul(n, a, { transposeB: true }) * sin, [32, 9, 32]), [1, 0, 2]), [3, 96, 32])], 2),
                [n, many, width], [q1, qHalf, width], [q2, qHalf, width], [cosQ, many, qHalf], [sinQ, many, qHalf]);
            npuRun(x, (x, q, keys, k, mask, values, v, o) => x + npuMatMul(npuReshape(npuTranspose(npuReshape(npuMatMul(
                npuSoftmax(npuMatMul(q, npuConcat([keys, k], 1), { transposeB: true }) / 8 + mask),
                npuConcat([values, v], 1)), [9, 32, 64]), [1, 0, 2]), [32, 576]), o, { transposeB: true }),
                [x, many, width], [q, groups, manyRows, size], [keys, groups, places, size], [k, groups, many, size],
                [mask, manyRows, manyAll], [values, groups, places, size], [v, groups, many, size], [o, width, width]);
            npuRun(n, (x, w) => (x / 64) / npuReduceMax(Math.abs(x / 64), 1, true) /
                Math.sqrt(npuMean(((x / 64) / npuReduceMax(Math.abs(x / 64), 1, true)) ** 2, 1, true)) * w,
                [x, many, width], [norm2, width]);
            npuRun(x, (x, n, gate, up, down) => x + npuMatMul(npuMatMul(n, gate, { transposeB: true }) *
                npuSigmoid(npuMatMul(n, gate, { transposeB: true })) * npuMatMul(n, up, { transposeB: true }), down, { transposeB: true }),
                [x, many, width], [n, many, width], [gate, inner, width], [up, inner, width], [down, width, inner]);

            for (let g = 0; g < groups; g++)
                for (let i = 0; i < count * size; i++) {
                    keys[(g * places + place) * size + i] = k[g * many * size + i];
                    values[(g * places + place) * size + i] = v[g * many * size + i];
                }
        }
        for (let t = 0; t < count; t++) this.mask[place + t] = 0;
        for (let i = 0; i < width; i++) this.x[i] = x[(count - 1) * width + i];
        this.ended();
    }

    private ended() {
        const x = this.x, n = this.n;
        const norm = this.norm, words = this.words, logits = this.logits;
        npuRun(n, (x, w) => (x / 64) / npuReduceMax(Math.abs(x / 64), 1, true) /
            Math.sqrt(npuMean(((x / 64) / npuReduceMax(Math.abs(x / 64), 1, true)) ** 2, 1, true)) * w,
            [x, 1, width], [norm, width]);
        npuRun(logits, (n, e) => npuMatMul(n, e, { transposeB: true }), [n, 1, width], [words, vocab, width]);
    }
}
