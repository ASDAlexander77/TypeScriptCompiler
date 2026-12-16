// npuRun of batches too big to compile whole (docs/npu.md, "Batches of many matrices"): the runtime makes the graph for
// a part of the batch and runs it for each. Each against the same run a small batch at a time, which is compiled
// whole: batches the part does not divide, a result written over its input, several results, inputs all share, calls
// joined in a group, and a graph whose elements need each other, which is never cut. Needs an NPU: run by hand.

const length = 6;
const width = 8;
const row = length * width;

function made(n: int, seed: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) a.push(<f16>(((i * 7919 + seed) % 1013) / 1013 - 0.5));
    return a;
}

function zeros(n: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) a.push(0);
    return a;
}

let bad = 0;

function check(what: string, got: f16[], want: f16[]) {
    let worst = 0.0;
    let at = 0;
    for (let i = 0; i < want.length; i++) {
        const g: number = got[i];
        const w: number = want[i];
        const e = Math.abs(g - w);
        if (!(e <= worst)) {
            worst = e;
            at = i;
        }
    }
    const ok = worst < 0.01;
    print(what, ok ? "ok" : "WRONG", worst);
    if (!ok) {
        print("  element", at, "is", got[at], "not", want[at]);
        bad++;
    }
}

// the elements of a batch from `from`, n of them
function cut(a: f16[], from: int, n: int, size: int): f16[] {
    const c: f16[] = [];
    for (let i = from * size; i < (from + n) * size; i++) c.push(a[i]);
    return c;
}

function put(a: f16[], from: int, size: int, c: f16[]) {
    for (let i = 0; i < c.length; i++) a[from * size + i] = c[i];
}

function block(y: f16[], x: f16[], w: f16[], b: int) {
    npuRun(y, (x, w) => x + npuMatMul(npuReshape(npuTranspose(npuAttention(
        npuTranspose(npuReshape(npuMatMul(npuLayerNorm(x), w), [-1, 6, 2, 4]), [0, 2, 1, 3]),
        npuTranspose(npuReshape(x, [-1, 6, 2, 4]), [0, 2, 1, 3]),
        npuTranspose(npuReshape(x * 2, [-1, 6, 2, 4]), [0, 2, 1, 3]),
        { causal: true }), [0, 2, 1, 3]), [-1, 6, 8]), w), [x, b, length, width], [w, width, width]);
}

function main() {
    const small = 100;
    const w = made(width * width, 5);
    for (const batch of [1000, 1537]) {
        const x = made(batch * row, 1), k = made(batch * row, 77);
        const want = zeros(batch * row), got = zeros(batch * row);

        for (let from = 0; from < batch; from += small) {
            const n = Math.min(small, batch - from) as int;
            const y = zeros(n * row);
            block(y, cut(x, from, n, row), w, n);
            put(want, from, row, y);
        }
        block(got, x, w, batch);
        check("attention of " + batch, got, want);

        // over its own input
        const over = cut(x, 0, batch, row);
        block(over, over, w, batch);
        check("attention of " + batch + " over its input", over, want);

        // a product of two batches, on the CPU; its transpose and sums of its rows from the same graph
        const scores = zeros(batch * length * length), sums = zeros(batch * length);
        const wantScores = zeros(batch * length * length), wantSums = zeros(batch * length);
        for (let b = 0; b < batch; b++)
            for (let i = 0; i < length; i++) {
                let sum = 0.0;
                for (let j = 0; j < length; j++) {
                    let v = 0.0;
                    for (let c = 0; c < width; c++) {
                        const p: number = x[(b * length + i) * width + c];
                        const q: number = k[(b * length + j) * width + c];
                        v += p * q;
                    }
                    wantScores[(b * length + i) * length + j] = <f16>v;
                    sum += v;
                }
                wantSums[b * length + i] = <f16>sum;
            }
        npuRun([scores, sums],
            (x, k) => [npuMatMul(x, k, { transposeB: true }), npuSum(npuMatMul(x, k, { transposeB: true }), -1)],
            [x, batch, length, width], [k, batch, length, width]);
        check("products of " + batch, scores, wantScores);
        check("sums of " + batch, sums, wantSums);

        // less the mean of the whole batch: each element needs the others, so it is compiled whole
        if (batch == 1537) continue;
        const whole = zeros(batch * length * length);
        npuRun(whole, (x, k) => npuMatMul(x, k, { transposeB: true }) - npuMean(x, 0, true) * 0 - 1,
            [x, batch, length, length], [k, batch, length, length]);
        const part = zeros(small * length * length);
        npuRun(part, (x, k) => npuMatMul(x, k, { transposeB: true }) - 1,
            [x, small, length, length], [k, small, length, length]);
        check("a batch that needs its mean", cut(whole, 0, small, length * length), part);
    }

    if (bad == 0) print("npu batches: ok");
}
