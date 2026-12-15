// npuLaunch's kernels with loops (docs/npu.md, "Loops"): `for (let k = a; k < b; k++)`, a and b known when compiling,
// unrolled into the graph, against the same kernels on the CPU: a 5-tap filter, a polynomial counted down, a 3 x 3
// box blur of a grid (nested loops, 9 shifted reads: more than 8 inputs), strides in a loop, a loop with an if and
// locals of its own, and the graph's limits: a 64-pass loop (some 320 operations) and a 5 x 5 blur (27 inputs)

@kernel
function filter(i: int, x: f16[], out: f16[], n: int) {
    let s: f16 = 0;
    if (i >= 2 && i < n - 2) {
        for (let k = -2; k <= 2; k++) {
            s += x[i + k] * (3 - k * k);
        }
    }
    out[i] = s * 0.125;
}

@kernel
function poly(i: int, x: f16[], out: f16[]) {
    const t = x[i] * 0.125;
    let p: f16 = 0;
    for (let k = 4; k >= 0; k--) {
        p = p * t + (k + 1);
    }
    out[i] = p;
}

@kernel
function blur(i: int, x: f16[], out: f16[], w: int, n: int) {
    let s: f16 = 0;
    if (i > w && i < n - w - 1) {
        for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
                s += x[i + dy * w + dx];
            }
        }
        s = s / 9;
    } else {
        s = x[i];
    }
    out[i] = s;
}

@kernel
function blur5(i: int, x: f16[], out: f16[], w: int, n: int) {
    let s: f16 = 0;
    if (i >= 2 * w + 2 && i < n - 2 * w - 2) {
        for (let dy = -2; dy <= 2; dy++) {
            for (let dx = -2; dx <= 2; dx++) {
                s += x[i + dy * w + dx];
            }
        }
    }
    out[i] = s * 0.03125;
}

@kernel
function chain(i: int, x: f16[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k < 64; k++) {
        s = s * 0.5 + x[i] * (k / 64);
    }
    out[i] = s;
}

@kernel
function pairs(i: int, x: f16[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k < 4; k += 2) {
        s += x[4 * i + k] - x[4 * i + k + 1];
    }
    out[i] = s;
}

@kernel
function clamped(i: int, x: f16[], out: f16[]) {
    let v = x[i];
    for (let k = 0; k < 3; k++) {
        const limit = 2 + k;
        if (v > limit) {
            v = v - 1;
        }
    }
    out[i] = v;
}

function make(n: int, k: int) {
    const x: f16[] = [];
    for (let i = 0; i < n; i++) x.push(<f16>(((i * k) % 13) - 6));
    return x;
}

let bad = 0;

function check(what: string, got: f16[], want: f16[], n: int) {
    for (let i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            print(what, "element", i, "is", got[i], "not", want[i]);
            bad++;
            return;
        }
    }
}

// a division on the NPU may round its f16 one step from the CPU's (a multiply by the divisor's reciprocal): within
// 2^-10 of the value
function near(what: string, got: f16[], want: f16[], n: int) {
    for (let i = 0; i < n; i++) {
        const d = <number>got[i] - <number>want[i];
        const a = <number>want[i] < 0 ? -<number>want[i] : <number>want[i];
        if (d > a / 1024 || -d > a / 1024) {
            print(what, "element", i, "is", got[i], "not", want[i]);
            bad++;
            return;
        }
    }
}

function main() {
    const n = 64;
    const x = make(n, 3);

    const f = make(n, 0);
    npuLaunch(filter, n, x, f, n);
    const cf = make(n, 0);
    for (let i = 0; i < n; i++) filter(i, x, cf, n);
    check("filter", f, cf, n);

    const p = make(n, 0);
    npuLaunch(poly, n, x, p);
    const cp = make(n, 0);
    for (let i = 0; i < n; i++) poly(i, x, cp);
    check("poly", p, cp, n);

    // an 8 x 8 grid; the edges keep their values
    const b = make(n, 0);
    npuLaunch(blur, n, x, b, 8, n);
    const cb = make(n, 0);
    for (let i = 0; i < n; i++) blur(i, x, cb, 8, n);
    near("blur", b, cb, n);

    const b5 = make(n, 0);
    npuLaunch(blur5, n, x, b5, 8, n);
    const cb5 = make(n, 0);
    for (let i = 0; i < n; i++) blur5(i, x, cb5, 8, n);
    near("blur5", b5, cb5, n);

    const ch = make(n, 0);
    npuLaunch(chain, n, x, ch);
    const cch = make(n, 0);
    for (let i = 0; i < n; i++) chain(i, x, cch);
    near("chain", ch, cch, n);

    const q = make(n / 4, 0);
    npuLaunch(pairs, n / 4, x, q);
    const cq = make(n / 4, 0);
    for (let i = 0; i < n / 4; i++) pairs(i, x, cq);
    check("pairs", q, cq, n / 4);

    const c = make(n, 0);
    npuLaunch(clamped, n, x, c);
    const cc = make(n, 0);
    for (let i = 0; i < n; i++) clamped(i, x, cc);
    check("clamped", c, cc, n);

    if (bad == 0) print("npu loops: ok");
}
