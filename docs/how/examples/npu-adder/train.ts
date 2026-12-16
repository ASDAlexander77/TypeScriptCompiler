// Trains the adder (model.ts) on the CPU, and prints its weights as weights.ts (README.md). The gradients are written
// out by hand; Adam does the rest. Sums with (a * 7 + b) % 10 == 3 are never trained on.

import {
    Layer, asked, clear, first, heads, heldOut, infer, inner, last, lastDeviation, layersAt, logits, outputAt,
    positionsAt, random, scale, second, size, square, steps, tokens, total, vocab, w, width, write
} from "./model";

// filled by main, not here: a compiler older than #1543's fix runs this before model.ts's own top level
const g: f32[] = [];
const m1: f32[] = [];
const m2: f32[] = [];
const dx: f32[] = [];
const dlogits: f32[] = [];
const dn: f32[] = [];
const dz: f32[] = [];
const dq: f32[] = [];
const dk: f32[] = [];
const dv: f32[] = [];
const du: f32[] = [];

function grow(a: f32[], n: int) {
    for (let i = 0; i < n; i++) a.push(0);
}

function allocate() {
    grow(g, total);
    grow(m1, total);
    grow(m2, total);
    grow(dx, steps * width);
    grow(dlogits, steps * vocab);
    grow(dn, steps * width);
    grow(dz, steps * width);
    grow(dq, steps * width);
    grow(dk, steps * width);
    grow(dv, steps * width);
    grow(du, steps * inner);
}

// the gradients of that product: da += dc · wᵀ, and g[at...] += aᵀ · dc
function multiplyBack(da: f32[], dc: f32[], a: f32[], at: int, rows: int, n: int, k: int) {
    for (let i = 0; i < rows; i++)
        for (let p = 0; p < n; p++) {
            const v = a[i * n + p];
            let s: f32 = 0;
            for (let j = 0; j < k; j++) {
                const d = dc[i * k + j];
                s += d * w[at + p * k + j];
                g[at + p * k + j] += v * d;
            }
            da[i * n + p] += s;
        }
}

function normalizeBack(dx: f32[], dy: f32[], y: f32[], deviation: f32[], rows: int) {
    for (let i = 0; i < rows; i++) {
        let mean: f32 = 0;
        let along: f32 = 0;
        for (let j = 0; j < width; j++) {
            mean += dy[i * width + j];
            along += dy[i * width + j] * y[i * width + j];
        }
        mean = mean / width;
        along = along / width;
        for (let j = 0; j < width; j++)
            dx[i * width + j] += (dy[i * width + j] - mean - y[i * width + j] * along) / deviation[i];
    }
}

// dx is the gradient of what the layer gives, then of what it was given
function backward(l: Layer) {
    const at = l.at;
    clear(du);
    multiplyBack(du, dx, l.u, at + square * 4 + width * inner, steps, inner, width);
    for (let i = 0; i < steps * inner; i++) if (l.u[i] <= 0) du[i] = 0;
    clear(dn);
    multiplyBack(dn, du, l.n2, at + square * 4, steps, width, inner);
    normalizeBack(dx, dn, l.n2, l.s2, steps);

    clear(dz);
    multiplyBack(dz, dx, l.z, at + square * 3, steps, width, width);
    clear(dq);
    clear(dk);
    clear(dv);
    for (let h = 0; h < heads; h++)
        for (let i = 0; i < steps; i++) {
            const row = (h * steps + i) * steps;
            // each score's share: p_j * (dz · v_j - the sum of p * (dz · v))
            let mean: f32 = 0;
            for (let j = 0; j <= i; j++) {
                let s: f32 = 0;
                for (let c = h * size; c < (h + 1) * size; c++) s += dz[i * width + c] * l.v[j * width + c];
                mean += l.scores[row + j] * s;
            }
            for (let j = 0; j <= i; j++) {
                const p = l.scores[row + j];
                let s: f32 = 0;
                for (let c = h * size; c < (h + 1) * size; c++) {
                    s += dz[i * width + c] * l.v[j * width + c];
                    dv[j * width + c] += p * dz[i * width + c];
                }
                const d = p * (s - mean) * scale;
                for (let c = h * size; c < (h + 1) * size; c++) {
                    dq[i * width + c] += d * l.k[j * width + c];
                    dk[j * width + c] += d * l.q[i * width + c];
                }
            }
        }
    clear(dn);
    multiplyBack(dn, dq, l.n1, at, steps, width, width);
    multiplyBack(dn, dk, l.n1, at + square, steps, width, width);
    multiplyBack(dn, dv, l.n1, at + square * 2, steps, width, width);
    normalizeBack(dx, dn, l.n1, l.s1, steps);
}

// the loss of the four digits of the answer, and dlogits its gradient
function loss(): number {
    let sum = 0.0;
    clear(dlogits);
    for (let i = asked - 1; i < steps; i++) {
        let largest = -1000000.0;
        for (let j = 0; j < vocab; j++) if (logits[i * vocab + j] > largest) largest = logits[i * vocab + j];
        let all = 0.0;
        for (let j = 0; j < vocab; j++) all += Math.exp(logits[i * vocab + j] - largest);
        for (let j = 0; j < vocab; j++) {
            const p = Math.exp(logits[i * vocab + j] - largest) / all;
            dlogits[i * vocab + j] = <f32>(p - (j == tokens[i + 1] ? 1.0 : 0.0));
            if (j == tokens[i + 1]) sum -= Math.log(p + 0.000000001);
        }
    }
    return sum;
}

function learn() {
    clear(dn);
    clear(dx);
    multiplyBack(dn, dlogits, last, outputAt, steps, width, vocab);
    normalizeBack(dx, dn, last, lastDeviation, steps);
    backward(second);
    backward(first);
    for (let i = 0; i < steps; i++)
        for (let j = 0; j < width; j++) {
            g[tokens[i] * width + j] += dx[i * width + j];
            g[positionsAt + i * width + j] += dx[i * width + j];
        }
}

// how many of `count` sums it was never trained on are right, each digit the likeliest after those it wrote itself
function accuracy(count: int): number {
    let right = 0;
    let asking = 0;
    while (asking < count) {
        const a = Math.floor(random() * 1000) as int;
        const b = Math.floor(random() * 1000) as int;
        if (!heldOut(a, b)) continue;
        asking++;
        write(a, b);
        let good = true;
        for (let i = asked - 1; i < steps; i++) {
            const expected = tokens[i + 1];
            infer();
            let best = 0;
            for (let j = 1; j < vocab; j++) if (logits[i * vocab + j] > logits[i * vocab + best]) best = j;
            if (best != expected) good = false;
            tokens[i + 1] = best;
        }
        if (good) right++;
    }
    return right / count;
}

function initialize() {
    for (let i = 0; i < total; i++) {
        // a normal distribution, near enough: the sum of 12 uniform ones
        let s = -6.0;
        for (let k = 0; k < 12; k++) s += random();
        w[i] = <f32>(s * (i < layersAt ? 0.1 : 0.08));
    }
}

const digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

// each weight in 4096ths, 3 letters of 6 bits
function printWeights() {
    print("// made by train.ts: each weight in 4096ths, plus 131072, as 3 digits of 64");
    print("export const weights =");
    let line = "";
    for (let i = 0; i < total; i++) {
        const v = (Math.round(w[i] * 4096) as int) + 131072;
        line += digits[Math.floor(v / 4096) as int];
        line += digits[(Math.floor(v / 64) as int) % 64];
        line += digits[v % 64];
        if (i % 36 == 35 || i == total - 1) {
            print("    \"" + line + "\"" + (i == total - 1 ? ";" : " +"));
            line = "";
        }
    }
}

const batch = 64;
const updates = 2000;

function main() {
    allocate();
    initialize();
    let b1 = 1.0;
    let b2 = 1.0;
    let recent = 0.0;
    for (let u = 1; u <= updates; u++) {
        clear(g);
        let sum = 0.0;
        for (let k = 0; k < batch; k++) {
            let a = Math.floor(random() * 1000) as int;
            let b = Math.floor(random() * 1000) as int;
            while (heldOut(a, b)) b = Math.floor(random() * 1000) as int;
            write(a, b);
            infer();
            sum += loss();
            learn();
        }

        // Adam: warmed up, then down along a cosine
        const rate = u < 200 ? 0.003 * u / 200 : 0.0015 * (1 + Math.cos(3.14159265 * u / updates)) + 0.00002;
        b1 = b1 * 0.9;
        b2 = b2 * 0.99;
        for (let i = 0; i < total; i++) {
            const d: number = g[i] / (batch * 4);
            m1[i] = <f32>(0.9 * m1[i] + 0.1 * d);
            m2[i] = <f32>(0.99 * m2[i] + 0.01 * d * d);
            w[i] = <f32>(w[i] - rate * (m1[i] / (1 - b1)) / (Math.sqrt(m2[i] / (1 - b2)) + 0.00000001));
        }

        recent += sum / (batch * 4);
        if (u % 500 == 0) {
            print("// update", u, "loss", recent / 500, "right", accuracy(200));
            recent = 0.0;
        }
    }

    // as they are printed
    for (let i = 0; i < total; i++) w[i] = <f32>(Math.round(w[i] * 4096) / 4096);
    print("// of 2000 sums not trained on, right:", accuracy(2000));
    printWeights();
}
