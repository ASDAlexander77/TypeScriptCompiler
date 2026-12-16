// SmolLM2-135M on the CPU, one token at a time: 30 layers of a Llama, each an attention of 9 heads of 64 (every 3 of
// them sharing their keys and values) and a network of 1536, each after a normalization by the root of the mean
// square. The keys and values of the tokens before are kept. chat.ts runs the same on the NPU.

import { Weights } from "./weights";

export const width = 576;
export const inner = 1536;
export const layers = 30;
export const heads = 9;
export const groups = 3; // of 3 heads
export const size = 64; // a head's
export const vocab = 49152;
export const context = 512; // tokens at most

class Layer {
    norm1: f32[];
    q: f32[];
    k: f32[];
    v: f32[];
    o: f32[];
    norm2: f32[];
    gate: f32[];
    up: f32[];
    down: f32[];
    keys: f32[] = [];
    values: f32[] = [];

    constructor(w: Weights, i: int) {
        const at = "model.layers." + i + ".";
        this.norm1 = w.single(at + "input_layernorm.weight");
        this.q = w.single(at + "self_attn.q_proj.weight");
        this.k = w.single(at + "self_attn.k_proj.weight");
        this.v = w.single(at + "self_attn.v_proj.weight");
        this.o = w.single(at + "self_attn.o_proj.weight");
        this.norm2 = w.single(at + "post_attention_layernorm.weight");
        this.gate = w.single(at + "mlp.gate_proj.weight");
        this.up = w.single(at + "mlp.up_proj.weight");
        this.down = w.single(at + "mlp.down_proj.weight");
        this.keys.length = context * groups * size;
        this.values.length = context * groups * size;
    }
}

function blank(n: int): f32[] {
    const r: f32[] = [];
    r.length = n;
    return r;
}

// y = w x, w of `rows` rows
function product(y: f32[], w: f32[], x: f32[], rows: int, columns: int) {
    for (let i = 0; i < rows; i++) {
        const at = i * columns;
        let a: f32 = 0, b: f32 = 0, c: f32 = 0, d: f32 = 0;
        for (let j = 0; j < columns; j += 4) {
            a += w[at + j] * x[j];
            b += w[at + j + 1] * x[j + 1];
            c += w[at + j + 2] * x[j + 2];
            d += w[at + j + 3] * x[j + 3];
        }
        y[i] = a + b + c + d;
    }
}

function normalized(y: f32[], x: f32[], weights: f32[]) {
    let sum = 0.0;
    for (let i = 0; i < width; i++) sum += x[i] * x[i];
    const scale = <f32>(1 / Math.sqrt(sum / width + 0.00001));
    for (let i = 0; i < width; i++) y[i] = x[i] * scale * weights[i];
}

// a head's numbers turned by the token's place: pairs i and i + 32 by place / 100000^(i / 32)
function turned(x: f32[], count: int, place: int) {
    for (let i = 0; i < size / 2; i++) {
        const angle = place * Math.pow(100000, -i / 32.0);
        const c = <f32>Math.cos(angle), s = <f32>Math.sin(angle);
        for (let h = 0; h < count; h++) {
            const a = x[h * size + i], b = x[h * size + i + size / 2];
            x[h * size + i] = a * c - b * s;
            x[h * size + i + size / 2] = b * c + a * s;
        }
    }
}

export class Model {
    private embedding: f32[];
    private norm: f32[];
    private layer: Layer[] = [];
    private x = blank(width);
    private n = blank(width);
    private q = blank(width);
    private k = blank(groups * size);
    private v = blank(groups * size);
    private y = blank(width);
    private a = blank(inner);
    private b = blank(inner);
    logits = blank(vocab);
    largest: number = 0; // in x, at any layer

    constructor(w: Weights) {
        this.embedding = w.single("model.embed_tokens.weight");
        this.norm = w.single("model.norm.weight");
        for (let i = 0; i < layers; i++) this.layer.push(new Layer(w, i));
    }

    // the token at this place: logits is then how likely each token is to come next
    run(token: int, place: int) {
        const x = this.x, n = this.n, q = this.q, k = this.k, v = this.v, y = this.y, a = this.a, b = this.b;
        for (let i = 0; i < width; i++) x[i] = this.embedding[token * width + i];
        for (const l of this.layer) {
            normalized(n, x, l.norm1);
            product(q, l.q, n, width, width);
            product(k, l.k, n, groups * size, width);
            product(v, l.v, n, groups * size, width);
            turned(q, heads, place);
            turned(k, groups, place);
            for (let i = 0; i < groups * size; i++) {
                l.keys[place * groups * size + i] = k[i];
                l.values[place * groups * size + i] = v[i];
            }
            for (let h = 0; h < heads; h++) {
                const g = (h / 3) as int;
                const scores: number[] = [];
                let most = -1.0e30;
                for (let t = 0; t <= place; t++) {
                    let sum: f32 = 0;
                    for (let i = 0; i < size; i++) sum += q[h * size + i] * l.keys[(t * groups + g) * size + i];
                    scores.push(sum / 8.0);
                    if (sum / 8.0 > most) most = sum / 8.0;
                }
                let total = 0.0;
                for (let t = 0; t <= place; t++) {
                    scores[t] = Math.exp(scores[t] - most);
                    total += scores[t];
                }
                for (let i = 0; i < size; i++) y[h * size + i] = 0;
                for (let t = 0; t <= place; t++) {
                    const share = <f32>(scores[t] / total);
                    for (let i = 0; i < size; i++) y[h * size + i] += share * l.values[(t * groups + g) * size + i];
                }
            }
            product(n, l.o, y, width, width);
            for (let i = 0; i < width; i++) x[i] += n[i];

            normalized(n, x, l.norm2);
            product(a, l.gate, n, inner, width);
            product(b, l.up, n, inner, width);
            for (let i = 0; i < inner; i++) a[i] = <f32>(a[i] / (1 + Math.exp(-a[i]))) * b[i];
            product(y, l.down, a, width, inner);
            for (let i = 0; i < width; i++) {
                x[i] += y[i];
                if (Math.abs(x[i]) > this.largest) this.largest = Math.abs(x[i]);
            }
        }
        normalized(n, x, this.norm);
        product(this.logits, this.embedding, n, vocab, width);
    }
}
