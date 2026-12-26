// SmolLM2-135M on the GPU (model.ts is the same on the CPU), in f32: any number of tokens at once, so a prompt is read
// in one go, and then one at a time. The weights, the keys and values of the tokens before and all between the layers
// are GpuArrays, so a token copies its number to the GPU, and back how likely each token is to come next.
// The products are matrix.ts's, of weights in f32, f16 or 4 bits; the rest of a layer is five kernels.

import { width, inner, layers, heads, groups, size, vocab } from "./model";
import { Weights } from "./weights";
import { Matrix } from "./matrix";

export const gpuPlaces = 256; // tokens at most: a block's threads, one for each in `attend`

const kvWidth = groups * size;
const qkvWidth = width + 2 * kvWidth;

// (in kernels: every constant a `float`, as a number beside one makes the step 64 bits)

// a block is a row of 576 numbers, 8 of them each thread's: divided by the root of their mean square, times the weights
@kernel({ block: 72 })
function normalize(i: int, y: float[], x: float[], weights: float[], from: int) {
    const parts = gpuShared<float>(72);
    const t = gpuThreadIndex(), to = gpuBlockIndex() * 576 + t * 8, at = from * 576 + to, w = t * 8;
    const mean: float = 0.001736111111, least: float = 0.00001, one: float = 1;
    const a: float = x[at], b: float = x[at + 1], c: float = x[at + 2], d: float = x[at + 3];
    const e: float = x[at + 4], f: float = x[at + 5], g: float = x[at + 6], h: float = x[at + 7];
    parts[t] = a * a + b * b + c * c + d * d + e * e + f * f + g * g + h * h;
    gpuBarrier();
    for (let s = 64; s > 0; s = s >> 1) {
        if (t < s && t + s < 72) parts[t] = parts[t] + parts[t + s];
        gpuBarrier();
    }
    const root: float = Math.sqrt(parts[0] * mean + least);
    const scale: float = one / root;
    y[to] = a * scale * weights[w];
    y[to + 1] = b * scale * weights[w + 1];
    y[to + 2] = c * scale * weights[w + 2];
    y[to + 3] = d * scale * weights[w + 3];
    y[to + 4] = e * scale * weights[w + 4];
    y[to + 5] = f * scale * weights[w + 5];
    y[to + 6] = g * scale * weights[w + 6];
    y[to + 7] = h * scale * weights[w + 7];
}

// a token's queries, keys and values, side by side in qkv: the first two are turned by its place, a number of a head's
// first half with the one 32 after it, and the last two are put where the tokens after it find them
@kernel
function place(c: int, row: int, q: float[], keys: float[], values: float[], qkv: float[], cos: float[], sin: float[],
    at: int) {
    const here = row * 960 + c, spot = at + row, j = c & 63;
    if (c >= 768) {
        values[(c - 768) * 256 + spot] = qkv[here];
        return;
    }
    const turn = spot * 32 + (j & 31);
    let v: float = 0;
    if (j < 32) v = qkv[here] * cos[turn] - qkv[here + 32] * sin[turn];
    else v = qkv[here] * cos[turn] + qkv[here - 32] * sin[turn];
    if (c < 576) q[row * 576 + c] = v;
    else keys[(((c - 576) >> 6) * 256 + spot) * 64 + j] = v;
}

// 8 numbers times 8 others: all read before the first is used, so the GPU's memory is waited for once, not 8 times
function eightOf(x: float[], i: int, y: float[], j: int): float {
    const a: float = y[j], b: float = y[j + 1], c: float = y[j + 2], d: float = y[j + 3];
    const e: float = y[j + 4], f: float = y[j + 5], g: float = y[j + 6], h: float = y[j + 7];
    const p: float = x[i], q: float = x[i + 1], r: float = x[i + 2], s: float = x[i + 3];
    const t: float = x[i + 4], u: float = x[i + 5], v: float = x[i + 6], w: float = x[i + 7];
    return a * p + b * q + c * r + d * s + e * t + f * u + g * v + h * w;
}

// how well a token's question fits the key of each token up to it. A block has 64 of those tokens, and 4 threads for
// each: a head's reads are more than one of the GPU's cores makes quickly
@kernel({ block: [256, 1, 1] })
function match(t: int, part: int, row: int, scores: float[], q: float[], keys: float[], at: int) {
    const sums = gpuShared<float>(256);
    const head = part % 9, token = ((part / 9) | 0) * 64 + (t >> 2), last = at + row;
    const from = (((head * 11) >> 5) * 256 + token) * 64 + (t & 3) * 16; // (head / 3)
    const mine = row * 576 + head * 64 + (t & 3) * 16;
    let sum: float = 0;
    if (token <= last) sum = eightOf(q, mine, keys, from) + eightOf(q, mine + 8, keys, from + 8);
    sums[t] = sum;
    gpuBarrier();
    if ((t & 3) == 0) {
        const eighth: float = 0.125, none: float = -3.0e38;
        const all: float = sums[t] + sums[t + 1] + sums[t + 2] + sums[t + 3];
        scores[(row * 9 + head) * 256 + token] = token <= last ? all * eighth : none;
    }
}

// the values, mixed by those scores. A block makes 16 numbers of a head's result, with 16 threads for each
@kernel({ block: [256, 1, 1] })
function attend(t: int, part: int, row: int, y: float[], scores: float[], values: float[], at: int, places: int) {
    const shares = gpuShared<float>(256), parts = gpuShared<float>(256);
    const head = part >> 2, last = at + row, one: float = 1;
    let score: float = -3.0e38;
    if (t < places) score = scores[(row * 9 + head) * 256 + t];
    parts[t] = score;
    gpuBarrier();
    for (let s = 128; s > 0; s = s >> 1) {
        if (t < s && parts[t + s] > parts[t]) parts[t] = parts[t + s];
        gpuBarrier();
    }
    const most: float = parts[0];
    gpuBarrier();
    let share: float = 0;
    if (t <= last) share = Math.exp(score - most);
    shares[t] = share;
    parts[t] = share;
    gpuBarrier();
    for (let s = 128; s > 0; s = s >> 1) {
        if (t < s) parts[t] = parts[t] + parts[t + s];
        gpuBarrier();
    }
    const total: float = parts[0];
    gpuBarrier();
    const number = (part & 3) * 16 + (t & 15), start = t & 240;
    let sum: float = 0;
    for (let p = start; p < start + 16 && p <= last; p += 8) {
        const from = (((head * 11) >> 5) * 64 + number) * 256 + p;
        const a: float = values[from], b: float = values[from + 1], c: float = values[from + 2];
        const d: float = values[from + 3], e: float = values[from + 4], f: float = values[from + 5];
        const g: float = values[from + 6], h: float = values[from + 7];
        sum += shares[p] * a + shares[p + 1] * b + shares[p + 2] * c + shares[p + 3] * d;
        sum += shares[p + 4] * e + shares[p + 5] * f + shares[p + 6] * g + shares[p + 7] * h;
    }
    parts[t] = sum;
    gpuBarrier();
    if (t < 16) {
        let all: float = 0;
        for (let k = t; k < 256; k += 16) all += parts[k];
        const scale: float = one / total;
        y[row * 576 + head * 64 + number] = all * scale;
    }
}

@kernel
function gated(c: int, row: int, y: float[], x: float[], columns: int) {
    const one: float = 1, gate: float = x[row * columns * 2 + c];
    const power: float = Math.exp(-gate);
    const open: float = one + power;
    const share: float = gate / open;
    y[row * columns + c] = share * x[row * columns * 2 + columns + c];
}

class GpuLayer {
    norm1: GpuArray<float>;
    qkv: Matrix;
    o: Matrix;
    norm2: GpuArray<float>;
    gateUp: Matrix;
    down: Matrix;
    keys = gpuArray<float>(groups * gpuPlaces * size);
    values = gpuArray<float>(groups * gpuPlaces * size);

    constructor(w: Weights, i: int, kind: string) {
        const at = "model.layers." + i + ".";
        this.norm1 = gpuArray(w.single(at + "input_layernorm.weight"));
        // (products with the same numbers are one product, of all their rows: fewer launches)
        this.qkv = new Matrix(w, [at + "self_attn.q_proj.weight", at + "self_attn.k_proj.weight",
            at + "self_attn.v_proj.weight"], width, kind);
        this.o = new Matrix(w, [at + "self_attn.o_proj.weight"], width, kind);
        this.norm2 = gpuArray(w.single(at + "post_attention_layernorm.weight"));
        this.gateUp = new Matrix(w, [at + "mlp.gate_proj.weight", at + "mlp.up_proj.weight"], width, kind);
        this.down = new Matrix(w, [at + "mlp.down_proj.weight"], inner, kind);
    }
}

export class GpuModel {
    private words: Matrix;
    private norm: GpuArray<float>;
    private layer: GpuLayer[] = [];
    private tokens = gpuArray<int>(gpuPlaces);
    private cos: GpuArray<float>;
    private sin: GpuArray<float>;
    private x = gpuArray<float>(gpuPlaces * width);
    private n = gpuArray<float>(gpuPlaces * width);
    private qkv = gpuArray<float>(gpuPlaces * qkvWidth);
    private q = gpuArray<float>(gpuPlaces * width);
    private y = gpuArray<float>(gpuPlaces * width);
    private scores = gpuArray<float>(gpuPlaces * heads * gpuPlaces);
    private both = gpuArray<float>(gpuPlaces * 2 * inner);
    private a = gpuArray<float>(gpuPlaces * inner);
    private likely = gpuArray<float>(vocab);
    private one: int[] = [0];
    logits: f32[] = [];

    // the weights kept as "f32", "f16" or "q4_0"
    constructor(w: Weights, kind: string) {
        this.words = new Matrix(w, ["model.embed_tokens.weight"], width, kind);
        this.norm = gpuArray(w.single("model.norm.weight"));
        for (let i = 0; i < layers; i++) this.layer.push(new GpuLayer(w, i, kind));
        const cos: f32[] = [], sin: f32[] = [];
        for (let p = 0; p < gpuPlaces; p++) {
            for (let i = 0; i < size / 2; i++) {
                const angle = p * Math.pow(100000, -i / 32.0);
                cos.push(<f32>Math.cos(angle));
                sin.push(<f32>Math.sin(angle));
            }
        }
        this.cos = gpuArray(cos);
        this.sin = gpuArray(sin);
        this.logits.length = vocab;
    }

    run(token: int, at: int) {
        this.one[0] = token;
        this.read(this.one, at);
    }

    // tokens from this place on: logits is then how likely each token is to come after the last of them
    read(tokens: int[], at: int) {
        const rows = tokens.length;
        const x = this.x, n = this.n, qkv = this.qkv, q = this.q, y = this.y, both = this.both, a = this.a;
        gpuWrite(this.tokens, tokens, 0);
        this.words.pick(x, this.tokens, rows);
        const blocks = (at + rows + 63) >> 6; // of 64 tokens, up to the last
        for (const l of this.layer) {
            gpuLaunch(normalize, rows * 72, n, x, l.norm1, 0);
            l.qkv.multiply(qkv, n, rows, qkvWidth, false);
            gpuLaunch(place, [qkvWidth, rows], q, l.keys, l.values, qkv, this.cos, this.sin, at);
            gpuLaunch(match, [gpuPlaces, heads * blocks, rows], this.scores, q, l.keys, at);
            gpuLaunch(attend, [gpuPlaces, heads * 4, rows], y, this.scores, l.values, at, blocks * 64);
            l.o.multiply(x, y, rows, width, true);

            gpuLaunch(normalize, rows * 72, n, x, l.norm2, 0);
            l.gateUp.multiply(both, n, rows, 2 * inner, false);
            gpuLaunch(gated, [inner, rows], a, both, inner);
            l.down.multiply(x, a, rows, width, true);
        }
        gpuLaunch(normalize, 72, n, x, this.norm, rows - 1);
        this.words.multiply(this.likely, n, 1, vocab, false);
        gpuRead(this.likely, this.logits);
    }
}
