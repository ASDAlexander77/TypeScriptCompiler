// The adder's model on the CPU, in 32-bit floats: what train.ts trains, and what run.ts compares the NPU with.
//
// A transformer that reads "347+085=" and writes the sum's digits, the last first: "2340" for 0432. Reversed, each
// digit needs the two above it and the carry of the digit just written, as a sum is done by hand. 2 layers of causal
// attention (4 heads) and a relu network, each after a layer normalization, no biases.

export const vocab = 12; // 0 to 9, + and =
export const steps = 11; // tokens read: "347+085=" and the first 3 digits of the answer
export const asked = 8; // tokens of the question
export const width = 48;
export const heads = 4;
export const inner = 96;
export const layers = 2;

// the weights, one after another: token and position embeddings, each layer's Q K V O W1 W2, and the output's
export const perLayer = width * width * 4 + width * inner * 2;
export const total = vocab * width + steps * width + layers * perLayer + width * vocab;

let seed = 12345.0;

export function random(): number {
    seed = (seed * 16807.0) % 2147483647.0;
    return seed / 2147483647.0;
}

export function zeros(n: int): f32[] {
    const a: f32[] = [];
    for (let i = 0; i < n; i++) a.push(0);
    return a;
}

export const w = zeros(total);

// c += a · w[at...], a [rows, n], w [n, k]
export function multiply(c: f32[], a: f32[], at: int, rows: int, n: int, k: int) {
    for (let i = 0; i < rows; i++)
        for (let p = 0; p < n; p++) {
            const v = a[i * n + p];
            for (let j = 0; j < k; j++) c[i * k + j] += v * w[at + p * k + j];
        }
}

export function clear(a: f32[]) {
    for (let i = 0; i < a.length; i++) a[i] = 0;
}

// y = each row of x less its mean, over its deviation (npuLayerNorm with no gamma and beta)
export function normalize(y: f32[], deviation: f32[], x: f32[], rows: int) {
    for (let i = 0; i < rows; i++) {
        let mean: f32 = 0;
        for (let j = 0; j < width; j++) mean += x[i * width + j];
        mean = mean / width;
        let sum: f32 = 0;
        for (let j = 0; j < width; j++) {
            const d = x[i * width + j] - mean;
            sum += d * d;
        }
        const s = <f32>Math.sqrt(sum / width + 0.00001);
        deviation[i] = s;
        for (let j = 0; j < width; j++) y[i * width + j] = (x[i * width + j] - mean) / s;
    }
}

// what a layer's forward pass keeps for its gradients
export class Layer {
    at: int;
    n1: f32[] = zeros(steps * width);
    s1: f32[] = zeros(steps);
    q: f32[] = zeros(steps * width);
    k: f32[] = zeros(steps * width);
    v: f32[] = zeros(steps * width);
    scores: f32[] = zeros(heads * steps * steps);
    z: f32[] = zeros(steps * width);
    n2: f32[] = zeros(steps * width);
    s2: f32[] = zeros(steps);
    u: f32[] = zeros(steps * inner);

    constructor(at: int) {
        this.at = at;
    }
}

export const size = width / heads;
export const square = width * width;
export const positionsAt = vocab * width;
export const layersAt = positionsAt + steps * width;
export const outputAt = layersAt + layers * perLayer;
export const scale = <f32>(1 / Math.sqrt(size));

export const first = new Layer(layersAt);
export const second = new Layer(layersAt + perLayer);
export const x = zeros(steps * width);
export const last = zeros(steps * width);
export const lastDeviation = zeros(steps);
export const logits = zeros(steps * vocab);

export function forward(l: Layer) {
    const at = l.at;
    normalize(l.n1, l.s1, x, steps);
    clear(l.q);
    clear(l.k);
    clear(l.v);
    clear(l.z);
    multiply(l.q, l.n1, at, steps, width, width);
    multiply(l.k, l.n1, at + square, steps, width, width);
    multiply(l.v, l.n1, at + square * 2, steps, width, width);
    for (let h = 0; h < heads; h++)
        for (let i = 0; i < steps; i++) {
            const row = (h * steps + i) * steps;
            let largest: f32 = -1000000;
            for (let j = 0; j <= i; j++) {
                let s: f32 = 0;
                for (let c = h * size; c < (h + 1) * size; c++) s += l.q[i * width + c] * l.k[j * width + c];
                s = s * scale;
                l.scores[row + j] = s;
                if (s > largest) largest = s;
            }
            let sum: f32 = 0;
            for (let j = 0; j <= i; j++) {
                const e = <f32>Math.exp(l.scores[row + j] - largest);
                l.scores[row + j] = e;
                sum += e;
            }
            for (let j = 0; j <= i; j++) {
                const p = l.scores[row + j] / sum;
                l.scores[row + j] = p;
                for (let c = h * size; c < (h + 1) * size; c++) l.z[i * width + c] += p * l.v[j * width + c];
            }
        }
    multiply(x, l.z, at + square * 3, steps, width, width);

    normalize(l.n2, l.s2, x, steps);
    clear(l.u);
    multiply(l.u, l.n2, at + square * 4, steps, width, inner);
    for (let i = 0; i < steps * inner; i++) if (l.u[i] < 0) l.u[i] = 0;
    multiply(x, l.u, at + square * 4 + width * inner, steps, inner, width);
}

export const tokens: int[] = [];
for (let i = 0; i < steps + 1; i++) tokens.push(0);

// "347+085=" and its answer, the last digit first
export function write(a: int, b: int) {
    const sum = a + b;
    tokens[0] = Math.floor(a / 100) as int;
    tokens[1] = (Math.floor(a / 10) as int) % 10;
    tokens[2] = a % 10;
    tokens[3] = 10;
    tokens[4] = Math.floor(b / 100) as int;
    tokens[5] = (Math.floor(b / 10) as int) % 10;
    tokens[6] = b % 10;
    tokens[7] = 11;
    tokens[8] = sum % 10;
    tokens[9] = (Math.floor(sum / 10) as int) % 10;
    tokens[10] = (Math.floor(sum / 100) as int) % 10;
    tokens[11] = Math.floor(sum / 1000) as int;
}

export function infer() {
    for (let i = 0; i < steps; i++)
        for (let j = 0; j < width; j++)
            x[i * width + j] = w[tokens[i] * width + j] + w[positionsAt + i * width + j];
    forward(first);
    forward(second);
    normalize(last, lastDeviation, x, steps);
    clear(logits);
    multiply(logits, last, outputAt, steps, width, vocab);
}

export function heldOut(a: int, b: int) {
    return (a * 7 + b) % 10 == 3;
}
