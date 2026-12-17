// NPU calls one after another, run as one graph (docs/npu.md, "Calls one after another"): the results against the same
// kernels on the CPU, for chains, in-place writes, a kernel read by npuRun and by npuMatMul's result, an array read,
// written and read again, a call over fewer elements (run one at a time), a check that throws in a group, numbers
// given to kernels, a call of no elements, a condition one call leaves and the next reads, and a group too big for one
// graph (run one at a time)

@kernel
function first(i: int, a: f16[], b: f16[], t: f16[]) {
    t[i] = a[i] * 2 + b[i];
}

@kernel
function second(i: int, t: f16[], out: f16[]) {
    out[i] = t[i] > 0 ? t[i] : t[i] * 0.25;
}

@kernel
function twice(i: int, x: f16[]) {
    x[i] = x[i] * 2;
}

@kernel
function addOne(i: int, x: f16[], y: f16[]) {
    y[i] = x[i] + 1;
}

@kernel
function scale(i: int, x: f16[], y: f16[], k: number, m: int) {
    y[i] = x[i] * k + m;
}

@kernel
function wobble(i: int, x: f16[]) {
    // whole numbers only, exact in f16
    const v = x[i] + 1;
    x[i] = v > 3 ? v - 5 : (v < -3 ? v + 5 : v * 2 - 1);
}

function make(n: int, k: int) {
    const x: f16[] = [];
    for (let i = 0; i < n; i++) x.push(<f16>(((i * k + again * 5) % 13) - 6));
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

let again = 0; // the second time through: other numbers, the groups' plans kept from the first

function groups() {
    const n = 64;
    const a = make(n, 3);
    const b = make(n, 5);

    // a chain: t from the first, read by the second
    const t = make(n, 0);
    const out = make(n, 0);
    npuLaunch(first, n, a, b, t);
    npuLaunch(second, n, t, out);
    const ct = make(n, 0);
    const cout = make(n, 0);
    for (let i = 0; i < n; i++) first(i, a, b, ct);
    for (let i = 0; i < n; i++) second(i, ct, cout);
    check("chain t", t, ct, n);
    check("chain out", out, cout, n);

    // in place, twice, then into another
    const x = make(n, 7);
    const y = make(n, 0);
    npuLaunch(twice, n, x);
    npuLaunch(twice, n, x);
    npuLaunch(addOne, n, x, y);
    const cx = make(n, 7);
    const cy = make(n, 0);
    for (let i = 0; i < n; i++) twice(i, cx);
    for (let i = 0; i < n; i++) twice(i, cx);
    for (let i = 0; i < n; i++) addOne(i, cx, cy);
    check("in place x", x, cx, n);
    check("in place y", y, cy, n);

    // a kernel's result read by npuRun as 8 x 8: its sums over rows
    const z = make(n, 0);
    const rows = make(8, 0);
    npuLaunch(addOne, n, a, z);
    npuRun(rows, (p) => npuSum(p, [1]), [z, 8, 8]);
    const crows = make(8, 0);
    for (let r = 0; r < 8; r++) {
        let s: number = 0;
        for (let c = 0; c < 8; c++) s += a[r * 8 + c] + 1;
        crows[r] = <f16>s;
    }
    check("npuRun of a kernel's result", rows, crows, 8);

    // a product, then a kernel of it
    const m1 = make(n, 1);
    const m2 = make(n, 2);
    const prod = make(n, 0);
    const relu = make(n, 0);
    npuMatMul(prod, m1, m2, 8, 8, 8);
    npuLaunch(second, n, prod, relu);
    const cprod = make(n, 0);
    const crelu = make(n, 0);
    for (let r = 0; r < 8; r++)
        for (let c = 0; c < 8; c++) {
            let s: number = 0;
            for (let k = 0; k < 8; k++) s += m1[r * 8 + k] * m2[k * 8 + c];
            cprod[r * 8 + c] = <f16>s;
        }
    for (let i = 0; i < n; i++) second(i, cprod, crelu);
    check("product", prod, cprod, n);
    check("kernel of a product", relu, crelu, n);

    // the second call over fewer elements: run one at a time
    const u = make(n, 0);
    const w = make(n, 0);
    npuLaunch(first, n, a, b, u);
    npuLaunch(second, 32, u, w);
    const cw = make(n, 0);
    for (let i = 0; i < 32; i++) second(i, ct, cw);
    check("fewer u", u, ct, n);
    check("fewer w", w, cw, n);

    // a check throws in the group: the call before it has run
    const short: f16[] = [1, 2];
    const v = make(n, 0);
    let thrown = false;
    try {
        npuLaunch(first, n, a, b, v);
        npuLaunch(second, n, short, out);
    } catch (e) {
        thrown = true;
    }
    if (!thrown) {
        print("the short array was not refused");
        bad++;
    }
    check("before the throw", v, ct, n);

    // the same array read, written, read again
    const q = make(n, 11);
    const r1 = make(n, 0);
    const r2 = make(n, 0);
    npuLaunch(addOne, n, q, r1);
    npuLaunch(twice, n, q);
    npuLaunch(addOne, n, q, r2);
    const cq = make(n, 11);
    const cr1 = make(n, 0);
    const cr2 = make(n, 0);
    for (let i = 0; i < n; i++) addOne(i, cq, cr1);
    for (let i = 0; i < n; i++) twice(i, cq);
    for (let i = 0; i < n; i++) addOne(i, cq, cr2);
    check("read", r1, cr1, n);
    check("written", q, cq, n);
    check("read again", r2, cr2, n);

    // numbers given to kernels: each call's own
    const s1 = make(n, 0);
    const s2 = make(n, 0);
    npuLaunch(scale, n, a, s1, 1.5, 2);
    npuLaunch(scale, n, s1, s2, 3, -1);
    const cs1 = make(n, 0);
    const cs2 = make(n, 0);
    for (let i = 0; i < n; i++) scale(i, a, cs1, 1.5, 2);
    for (let i = 0; i < n; i++) scale(i, cs1, cs2, 3, -1);
    check("numbers 1", s1, cs1, n);
    check("numbers 2", s2, cs2, n);

    // a call of no elements in a group: the others still run
    const e1 = make(n, 0);
    const none = make(8, 0);
    npuLaunch(addOne, n, a, e1);
    npuRun(none, (p) => p * 2, [a, 0, 8]);
    const ce1 = make(n, 0);
    for (let i = 0; i < n; i++) addOne(i, a, ce1);
    check("beside a call of no elements", e1, ce1, n);

    // a condition left by one call (1 or 0), read by the next
    const flags = make(n, 0);
    const counts = make(8, 0);
    npuRun(flags, (p) => p > 0, [a, 8, 8]);
    npuRun(counts, (p) => npuSum(p, [1]), [flags, 8, 8]);
    const cflags = make(n, 0);
    const ccounts = make(8, 0);
    for (let i = 0; i < n; i++) cflags[i] = a[i] > 0 ? 1 : 0;
    for (let r = 0; r < 8; r++) {
        let s: number = 0;
        for (let c = 0; c < 8; c++) s += cflags[r * 8 + c];
        ccounts[r] = <f16>s;
    }
    check("condition", flags, cflags, n);
    check("condition read", counts, ccounts, 8);

    // a group too big for one graph: run one at a time
    const big = make(n, 5);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    npuLaunch(wobble, n, big);
    const cbig = make(n, 5);
    for (let r = 0; r < 12; r++) for (let i = 0; i < n; i++) wobble(i, cbig);
    check("big", big, cbig, n);

    // npuMatMul, then two results of its product seen with other sizes, then one of them and a number
    const ma = make(16, 2), mb = make(16, 6);
    const mc = make(16, 0), sums = make(2, 0), tops = make(2, 0), last = make(2, 0);
    npuMatMul(mc, ma, mb, 4, 4, 4);
    npuRun([sums, tops], (c) => [npuSum(c, [1]), npuReduceMax(c, [1])], [mc, 2, 8]);
    npuLaunch(scale, 2, sums, last, 0.5, 3);
    const cc = make(16, 0), csums = make(2, 0), ctops = make(2, 0), clast = make(2, 0);
    for (let r = 0; r < 4; r++)
        for (let c = 0; c < 4; c++) {
            let s: number = 0;
            for (let k = 0; k < 4; k++) s += <number>ma[r * 4 + k] * mb[k * 4 + c];
            cc[r * 4 + c] = <f16>s;
        }
    for (let r = 0; r < 2; r++) {
        let s: number = 0, top: number = cc[r * 8];
        for (let k = 0; k < 8; k++) {
            s += cc[r * 8 + k];
            if (cc[r * 8 + k] > top) top = cc[r * 8 + k];
        }
        csums[r] = <f16>s;
        ctops[r] = <f16>top;
    }
    for (let i = 0; i < 2; i++) scale(i, csums, clast, 0.5, 3);
    check("product", mc, cc, 16);
    check("sums", sums, csums, 2);
    check("largest", tops, ctops, 2);
    check("last", last, clast, 2);
}

function main() {
    groups();
    again = 1;
    groups();
    if (bad == 0) print("npu groups: ok");
}
