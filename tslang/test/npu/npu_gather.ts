// npuLaunch's kernels that read x[a * i + b] (a stride) and x[a * idx[i] + b] (a gather, idx an array of the kernel)
// (docs/npu.md, "Neighbours and the index"), against the same kernels on the CPU: a downsample, a reverse, a
// permutation, a scaled gather, an index past the array (0, guarded on the CPU), and a stride in a group of calls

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
function odd(i: int, x: f16[], idx: f16[], out: f16[]) {
    out[i] = x[2 * idx[i] + 1];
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

    // a scaled gather: odd elements, by an index of n / 2 values
    const half = make(n / 2, 0);
    for (let i = 0; i < n / 2; i++) half[i] = <f16>(n / 2 - 1 - i);
    const o = make(n / 2, 0);
    npuLaunch(odd, n / 2, x, half, o);
    const co = make(n / 2, 0);
    for (let i = 0; i < n / 2; i++) odd(i, x, half, co);
    check("odd", o, co, n / 2);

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

    if (bad == 0) print("npu gather: ok");
}
