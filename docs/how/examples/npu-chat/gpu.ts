// SmolLM2-135M on the GPU (model.ts is the same on the CPU), in f32: any number of tokens at once, so a prompt is read
// in one go, and then one at a time. The weights, the keys and values of the tokens before and all between the layers
// are GpuArrays, so a token copies its number to the GPU, and back how likely each token is to come next.
// The products are gpuMatMul's; the rest of a layer is four kernels.

import { width, inner, layers, heads, groups, size, vocab } from "./model";
import { Weights } from "./weights";

export const gpuPlaces = 256; // tokens at most: a block's threads, one for each in `attend`

const kvWidth = groups * size;
const qkvWidth = width + 2 * kvWidth;

// (in kernels: every constant a `float`, as a number beside one makes the step 64 bits)

@kernel
function pick(c: int, row: int, x: float[], words: float[], tokens: int[], columns: int) {
    x[row * columns + c] = words[tokens[row] * columns + c];
}

// a block is a row of 576 numbers, 9 of them each thread's: divided by the root of their mean square, times the weights
@kernel({ block: 64 })
function normalize(i: int, y: float[], x: float[], weights: float[], from: int) {
    const parts = gpuShared<float>(64);
    const t = gpuThreadIndex(), row = gpuBlockIndex() * 576;
    const mean: float = 0.001736111111, least: float = 0.00001, one: float = 1;
    let sum: float = 0;
    for (let j = t * 9; j < t * 9 + 9; j++) sum += x[from * 576 + row + j] * x[from * 576 + row + j];
    parts[t] = sum;
    gpuBarrier();
    for (let s = 32; s > 0; s = s >> 1) {
        if (t < s) parts[t] = parts[t] + parts[t + s];
        gpuBarrier();
    }
    const root: float = Math.sqrt(parts[0] * mean + least);
    const scale: float = one / root;
    for (let j = t * 9; j < t * 9 + 9; j++) y[row + j] = x[from * 576 + row + j] * scale * weights[j];
}

// a token's queries, keys and values, side by side in qkv: the first two are turned by its place, a number of a head's
// first half with the one 32 after it, and the last two are put where the tokens after it find them
@kernel
function place(c: int, row: int, q: float[], keys: float[], values: float[], qkv: float[], cos: float[], sin: float[],
    at: int) {
    const here = row * 960 + c, spot = at + row, j = c & 63;
    if (c >= 768) {
        values[(((c - 768) >> 6) * 256 + spot) * 64 + j] = qkv[here];
        return;
    }
    const turn = spot * 32 + (j & 31);
    let v: float = 0;
    if (j < 32) v = qkv[here] * cos[turn] - qkv[here + 32] * sin[turn];
    else v = qkv[here] * cos[turn] + qkv[here - 32] * sin[turn];
    if (c < 576) q[row * 576 + c] = v;
    else keys[(((c - 576) >> 6) * 256 + spot) * 64 + j] = v;
}

// a block is a head of a token: a thread for each token up to it, and then 4 for each number of the result
@kernel({ block: [256, 1, 1] })
function attend(t: int, head: int, row: int, y: float[], q: float[], keys: float[], values: float[], at: int) {
    const shares = gpuShared<float>(256), parts = gpuShared<float>(256);
    const group = ((head * 11) >> 5) * 256; // head / 3
    const mine = row * 576 + head * 64, last = at + row;
    const eighth: float = 0.125, one: float = 1;
    let score: float = -3.0e38;
    if (t <= last) {
        let sum: float = 0;
        for (let i = 0; i < 64; i++) sum += q[mine + i] * keys[(group + t) * 64 + i];
        score = sum * eighth;
    }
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
    const number = t & 63, start = t & 192;
    let sum: float = 0;
    for (let p = start; p < start + 64 && p <= last; p++) sum += shares[p] * values[(group + p) * 64 + number];
    parts[t] = sum;
    gpuBarrier();
    if (t < 64) {
        const scale: float = one / total;
        y[mine + t] = (parts[t] + parts[t + 64] + parts[t + 128] + parts[t + 192]) * scale;
    }
}

@kernel
function gated(c: int, row: int, y: float[], x: float[], columns: int) {
    const one: float = 1, gate: float = x[row * columns * 2 + c];
    const open: float = one + Math.exp(-gate);
    const share: float = gate / open;
    y[row * columns + c] = share * x[row * columns * 2 + columns + c];
}

// arrays one after another
function joined(parts: f32[][]): f32[] {
    let n = 0;
    for (const p of parts) n += p.length;
    const r: f32[] = [];
    r.length = n;
    let at = 0;
    for (const p of parts) {
        for (let i = 0; i < p.length; i++) r[at + i] = p[i];
        at += p.length;
    }
    return r;
}

class GpuLayer {
    norm1: GpuArray<float>;
    qkv: GpuArray<float>;
    o: GpuArray<float>;
    norm2: GpuArray<float>;
    gateUp: GpuArray<float>;
    down: GpuArray<float>;
    keys = gpuArray<float>(groups * gpuPlaces * size);
    values = gpuArray<float>(groups * gpuPlaces * size);

    constructor(w: Weights, i: int) {
        const at = "model.layers." + i + ".";
        this.norm1 = gpuArray(w.single(at + "input_layernorm.weight"));
        // (products with the same numbers are one product, of all their rows: fewer launches)
        this.qkv = gpuArray(joined([w.single(at + "self_attn.q_proj.weight"), w.single(at + "self_attn.k_proj.weight"),
            w.single(at + "self_attn.v_proj.weight")]));
        this.o = gpuArray(w.single(at + "self_attn.o_proj.weight"));
        this.norm2 = gpuArray(w.single(at + "post_attention_layernorm.weight"));
        this.gateUp = gpuArray(joined([w.single(at + "mlp.gate_proj.weight"), w.single(at + "mlp.up_proj.weight")]));
        this.down = gpuArray(w.single(at + "mlp.down_proj.weight"));
    }
}

export class GpuModel {
    private words: GpuArray<float>;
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
    private both = gpuArray<float>(gpuPlaces * 2 * inner);
    private a = gpuArray<float>(gpuPlaces * inner);
    private likely = gpuArray<float>(vocab);
    private one: int[] = [0];
    logits: f32[] = [];

    constructor(w: Weights) {
        this.words = gpuArray(w.single("model.embed_tokens.weight"));
        this.norm = gpuArray(w.single("model.norm.weight"));
        for (let i = 0; i < layers; i++) this.layer.push(new GpuLayer(w, i));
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
        gpuLaunch(pick, [width, rows], x, this.words, this.tokens, width);
        for (const l of this.layer) {
            gpuLaunch(normalize, rows * 64, n, x, l.norm1, 0);
            gpuMatMul(qkv, n, l.qkv, rows, qkvWidth, width, { transposeB: true });
            gpuLaunch(place, [qkvWidth, rows], q, l.keys, l.values, qkv, this.cos, this.sin, at);
            gpuLaunch(attend, [gpuPlaces, heads, rows], y, q, l.keys, l.values, at);
            gpuMatMul(x, y, l.o, rows, width, width, { transposeB: true, accumulate: true });

            gpuLaunch(normalize, rows * 64, n, x, l.norm2, 0);
            gpuMatMul(both, n, l.gateUp, rows, 2 * inner, width, { transposeB: true });
            gpuLaunch(gated, [inner, rows], a, both, inner);
            gpuMatMul(x, a, l.down, rows, width, inner, { transposeB: true, accumulate: true });
        }
        gpuLaunch(normalize, 64, n, x, this.norm, rows - 1);
        gpuMatMul(this.likely, n, this.words, 1, vocab, width, { transposeB: true });
        gpuRead(this.likely, this.logits);
    }
}
