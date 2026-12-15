// npuLaunch's kernels that read x[a * i + b] (a stride) and x[idx[i]] (a gather, idx an array of the kernel)
// (docs/npu.md, "Neighbours and the index"), against the same kernels on the CPU: a downsample, a reverse, a
// permutation, a lookup table shorter than n, fractional indices (truncated, as the CPU's), an index past the array
// (0, guarded on the CPU), and a stride and a gather in groups of calls

@kernel
function halve(i: int, x: f16[], out: f16[]) {
    out[i] = (x[2 * i] + x[2 * i + 1]) * 0.5;
}

@kernel
function reverse(i: int, x: f16[], out: f16[], n: int) {
    out[i] = x[n - 1 - i];
}

@kernel
function permute(i: int, x: f16[], idx: f16[], out: f16[]) {
    out[i] = x[idx[i]] * 2 + idx[i];
}

@kernel
function lookup(i: int, table: f16[], idx: f16[], out: f16[]) {
    out[i] = table[idx[i]] + 1;
}

@kernel
function rotate(i: int, idx: f16[], n: int) {
    idx[i] = n - 1 - idx[i];
}

@kernel
function guarded(i: int, x: f16[], idx: f16[], out: f16[], n: int) {
    out[i] = idx[i] >= 0 && idx[i] < n ? x[idx[i]] : 0;
}

@kernel
function double(i: int, x: f16[], y: f16[]) {
    y[i] = x[i] * 2;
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
    const x = make(n, 3);

    // a downsample: n / 2 elements from pairs
    const h = make(n / 2, 0);
    npuLaunch(halve, n / 2, x, h);
    const ch = make(n / 2, 0);
    for (let i = 0; i < n / 2; i++) halve(i, x, ch);
    check("halve", h, ch, n / 2);

    // a reverse: a negative stride, a run-time offset
    const r = make(n, 0);
    npuLaunch(reverse, n, x, r, n);
    const cr = make(n, 0);
    for (let i = 0; i < n; i++) reverse(i, x, cr, n);
    check("reverse", r, cr, n);

    // a permutation
    const idx = make(n, 0);
    for (let i = 0; i < n; i++) idx[i] = <f16>((i * 37) % n);
    const p = make(n, 0);
    npuLaunch(permute, n, x, idx, p);
    const cp = make(n, 0);
    for (let i = 0; i < n; i++) permute(i, x, idx, cp);
    check("permute", p, cp, n);

    // a lookup table of 8 values for n indices (no length check on it), fractional indices truncated
    const table: f16[] = [10, 11, 12, 13, 14, 15, 16, 17];
    const codes = make(n, 0);
    for (let i = 0; i < n; i++) codes[i] = <f16>((i % 8) + (i % 4) * 0.25);
    const l = make(n, 0);
    npuLaunch(lookup, n, table, codes, l);
    const cl = make(n, 0);
    for (let i = 0; i < n; i++) lookup(i, table, codes, cl);
    check("lookup", l, cl, n);

    // indices outside the array, guarded: the NPU reads 0 there, as the CPU's guard gives
    const wild = make(n, 0);
    for (let i = 0; i < n; i++) wild[i] = <f16>(i % 3 == 0 ? -5 : i % 3 == 1 ? n + 7 : i);
    const g = make(n, 0);
    npuLaunch(guarded, n, x, wild, g, n);
    const cg = make(n, 0);
    for (let i = 0; i < n; i++) guarded(i, x, wild, cg, n);
    check("guarded", g, cg, n);

    // a stride in a group: the call before it has run
    const d = make(n, 0);
    const dh = make(n / 2, 0);
    npuLaunch(double, n, x, d);
    npuLaunch(halve, n / 2, d, dh);
    const cd = make(n, 0);
    const cdh = make(n / 2, 0);
    for (let i = 0; i < n; i++) double(i, x, cd);
    for (let i = 0; i < n / 2; i++) halve(i, cd, cdh);
    check("group", dh, cdh, n / 2);

    // a gather in a group, after a call writing its index array: the gather reads the index as that call leaves it
    const turn = make(n, 0);
    for (let i = 0; i < n; i++) turn[i] = <f16>i;
    const t = make(n, 0);
    npuLaunch(rotate, n, turn, n);
    npuLaunch(permute, n, x, turn, t);
    const cturn = make(n, 0);
    for (let i = 0; i < n; i++) cturn[i] = <f16>i;
    const ct = make(n, 0);
    for (let i = 0; i < n; i++) rotate(i, cturn, n);
    for (let i = 0; i < n; i++) permute(i, x, cturn, ct);
    check("group gather", t, ct, n);

    if (bad == 0) print("npu gather: ok");
}
