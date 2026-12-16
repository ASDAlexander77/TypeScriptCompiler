// The adder on the NPU (README.md): a small transformer that adds two numbers of up to 3 digits, trained by train.ts.
// Each line of `think` is one npuRun, a step of the network; calls one after another run as one graph, so a batch
// of sums goes through the whole network in one run. The same model on the CPU (model.ts) is timed beside it.

import { vocab, steps, asked, width, inner, total, perLayer, positionsAt, layersAt, outputAt, w, tokens, logits, write,
    infer, heldOut, random } from "./model";
import { weights } from "./weights";

const count = 1024; // sums asked
const batch = 64; // of them at once: the NPU's compiler takes 6 s for this graph, once, and 36 s for one of 200

function letter(c: int): int {
    return c >= 97 ? c - 71 : c >= 65 && c <= 90 ? c - 65 : c == 45 ? 62 : c == 95 ? 63 : c + 4;
}

// each weight is 3 letters, in 4096ths plus 131072 (train.ts's printWeights)
function load() {
    for (let i = 0; i < total; i++) {
        const v = letter(weights.charCodeAt(i * 3)) * 4096 + letter(weights.charCodeAt(i * 3 + 1)) * 64 +
            letter(weights.charCodeAt(i * 3 + 2));
        w[i] = <f32>((v - 131072) / 4096);
    }
}

function part(a: f16[], at: int, n: int) {
    for (let i = 0; i < n; i++) a.push(<f16>w[at + i]);
}

function blank(a: f16[], n: int) {
    for (let i = 0; i < n; i++) a.push(0);
}

// filled by main, not here: a compiler older than #1543's fix runs this before model.ts's own top level
const embedding: f16[] = [];
const positions: f16[] = [];
const q1: f16[] = [];
const k1: f16[] = [];
const v1: f16[] = [];
const o1: f16[] = [];
const up1: f16[] = [];
const down1: f16[] = [];
const q2: f16[] = [];
const k2: f16[] = [];
const v2: f16[] = [];
const o2: f16[] = [];
const up2: f16[] = [];
const down2: f16[] = [];
const output: f16[] = [];

// [batch, steps] tokens, and [batch, steps, vocab] how likely each token is to come next
const ids: f16[] = [];
const next: f16[] = [];
const state: f16[] = [];

function prepare() {
    load();
    const matrix = width * width;
    const layer2At = layersAt + perLayer;
    part(embedding, 0, vocab * width);
    part(positions, positionsAt, steps * width);
    part(q1, layersAt, matrix);
    part(k1, layersAt + matrix, matrix);
    part(v1, layersAt + matrix * 2, matrix);
    part(o1, layersAt + matrix * 3, matrix);
    part(up1, layersAt + matrix * 4, width * inner);
    part(down1, layersAt + matrix * 4 + width * inner, inner * width);
    part(q2, layer2At, matrix);
    part(k2, layer2At + matrix, matrix);
    part(v2, layer2At + matrix * 2, matrix);
    part(o2, layer2At + matrix * 3, matrix);
    part(up2, layer2At + matrix * 4, width * inner);
    part(down2, layer2At + matrix * 4 + width * inner, inner * width);
    part(output, outputAt, width * vocab);
    blank(ids, batch * steps);
    blank(next, batch * steps * vocab);
    blank(state, batch * steps * width);
}

// (4 heads of 12: [sums, 11, 48] to [sums, 4, 11, 12] and back)
function think() {
    npuRun(state, (e, p, t) => npuGather(e, t) + p,
        [embedding, vocab, width], [positions, steps, width], [ids, batch, steps]);
    npuRun(state, (x, q, k, v, o) => x + npuMatMul(npuReshape(npuTranspose(npuAttention(
        npuTranspose(npuReshape(npuMatMul(npuLayerNorm(x), q), [-1, 11, 4, 12]), [0, 2, 1, 3]),
        npuTranspose(npuReshape(npuMatMul(npuLayerNorm(x), k), [-1, 11, 4, 12]), [0, 2, 1, 3]),
        npuTranspose(npuReshape(npuMatMul(npuLayerNorm(x), v), [-1, 11, 4, 12]), [0, 2, 1, 3]),
        { causal: true }), [0, 2, 1, 3]), [-1, 11, 48]), o),
        [state, batch, steps, width], [q1, width, width], [k1, width, width], [v1, width, width], [o1, width, width]);
    npuRun(state, (x, u, d) => x + npuMatMul(npuRelu(npuMatMul(npuLayerNorm(x), u)), d),
        [state, batch, steps, width], [up1, width, inner], [down1, inner, width]);
    npuRun(state, (x, q, k, v, o) => x + npuMatMul(npuReshape(npuTranspose(npuAttention(
        npuTranspose(npuReshape(npuMatMul(npuLayerNorm(x), q), [-1, 11, 4, 12]), [0, 2, 1, 3]),
        npuTranspose(npuReshape(npuMatMul(npuLayerNorm(x), k), [-1, 11, 4, 12]), [0, 2, 1, 3]),
        npuTranspose(npuReshape(npuMatMul(npuLayerNorm(x), v), [-1, 11, 4, 12]), [0, 2, 1, 3]),
        { causal: true }), [0, 2, 1, 3]), [-1, 11, 48]), o),
        [state, batch, steps, width], [q2, width, width], [k2, width, width], [v2, width, width], [o2, width, width]);
    npuRun(state, (x, u, d) => x + npuMatMul(npuRelu(npuMatMul(npuLayerNorm(x), u)), d),
        [state, batch, steps, width], [up2, width, inner], [down2, inner, width]);
    npuRun(next, (x, o) => npuMatMul(npuLayerNorm(x), o), [state, batch, steps, width], [output, width, vocab]);
}

// the sums asked, and the answers: a digit for every sum of a batch at once, each the likeliest after those before it
const as: int[] = [];
const bs: int[] = [];
const answers: int[] = [];

function ask(from: int) {
    for (let s = 0; s < batch; s++) {
        write(as[from + s], bs[from + s]);
        for (let i = 0; i < steps; i++) ids[s * steps + i] = i < asked ? <f16>tokens[i] : <f16>0;
        answers[from + s] = 0;
    }
    let place = 1;
    for (let i = asked - 1; i < steps; i++) {
        think();
        for (let s = 0; s < batch; s++) {
            const row = (s * steps + i) * vocab;
            let best = 0;
            for (let j = 1; j < vocab; j++) if (next[row + j] > next[row + best]) best = j;
            if (i + 1 < steps) ids[s * steps + i + 1] = <f16>best;
            answers[from + s] += best * place;
        }
        place *= 10;
    }
}

function askAll() {
    for (let from = 0; from < count; from += batch) ask(from);
}

function askCpu(a: int, b: int): int {
    write(a, b);
    let answer = 0;
    let place = 1;
    for (let i = asked - 1; i < steps; i++) {
        infer();
        let best = 0;
        for (let j = 1; j < vocab; j++) if (logits[i * vocab + j] > logits[i * vocab + best]) best = j;
        tokens[i + 1] = best;
        answer += best * place;
        place *= 10;
    }
    return answer;
}

function main() {
    prepare();
    while (as.length < count) {
        const a = Math.floor(random() * 1000) as int;
        const b = Math.floor(random() * 1000) as int;
        if (!heldOut(a, b)) continue;
        as.push(a);
        bs.push(b);
        answers.push(0);
    }

    let start = Date.now();
    ask(0); // the first run compiles the graph, and keeps it on disk for the next
    print("the graph was ready in", Date.now() - start, "ms");

    askAll();
    for (let s = 0; s < 8; s++) print(as[s], "+", bs[s], "=", answers[s]);

    let right = 0;
    for (let s = 0; s < count; s++) if (answers[s] == as[s] + bs[s]) right++;
    print("right:", right, "of", count, "sums it never saw in training");

    start = Date.now();
    for (let k = 0; k < 20; k++) askAll();
    print("NPU:", (Date.now() - start) / 20, "ms for", count, "sums");

    start = Date.now();
    let same = 0;
    for (let s = 0; s < count; s++) if (askCpu(as[s], bs[s]) == answers[s]) same++;
    print("CPU, one thread:", Date.now() - start, "ms;", same, "answers the same");
}
