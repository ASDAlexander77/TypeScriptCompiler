// NPU calls one after another, run as one graph (docs/npu.md, "Calls one after another"): the results against the same
// kernels on the CPU, for chains, in-place writes, a kernel read by npuRun and by npuMatMul's result, an array read,
// written and read again, a call over fewer elements (run one at a time), and a check that throws in a group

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

function main() {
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

    if (bad == 0) print("npu groups: ok");
}
