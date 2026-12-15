// npuLaunch's gathers by int[] and number[] index arrays (docs/npu.md, "Neighbours and the index"), and an index read
// through a local (`const j = idx[i]; x[j]`), against the same kernels on the CPU: a permutation of 5000 elements
// (past an f16's 2048), fractional number[] indices (truncated), two arrays gathered by one local index, and indices
// of "none" (-1, n) guarding their own reads (masks of the index array's values)

@kernel
function permute(i: int, x: f16[], idx: int[], out: f16[]) {
    out[i] = x[idx[i]] + 1;
}

@kernel
function pick(i: int, x: f16[], at: number[], out: f16[]) {
    out[i] = x[at[i]] * 2;
}

@kernel
function pair(i: int, x: f16[], y: f16[], idx: int[], out: f16[]) {
    const j = idx[i];
    out[i] = x[j] - y[j];
}

@kernel
function pairHalf(i: int, x: f16[], y: f16[], idx: f16[], out: f16[]) {
    const j = idx[i];
    out[i] = x[j] * y[j] + j;
}

@kernel
function lookup(i: int, x: f16[], idx: int[], out: f16[], n: int) {
    const j = idx[i];
    out[i] = j >= 0 && j < n ? x[j] : -1;
}

@kernel
function within(i: int, x: f16[], at: number[], out: f16[], n: int) {
    out[i] = at[i] < n ? x[at[i]] * 2 : 0;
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
    // 5000 elements, each its own value (i % 1000 - 500), read in reverse: indices past 2048 exact
    const big = 5000;
    const x: f16[] = [];
    for (let i = 0; i < big; i++) x.push(<f16>((i % 1000) - 500));
    const reversed: int[] = [];
    for (let i = 0; i < big; i++) reversed.push(big - 1 - i);
    const p = make(big, 0);
    npuLaunch(permute, big, x, reversed, p);
    const cp = make(big, 0);
    for (let i = 0; i < big; i++) permute(i, x, reversed, cp);
    check("permute", p, cp, big);

    // number[] indices with fractions: truncated, as the CPU's
    const n = 64;
    const y = make(n, 3);
    const at: number[] = [];
    for (let i = 0; i < n; i++) at.push(((i * 7) % n) + (i % 4) * 0.25);
    const q = make(n, 0);
    npuLaunch(pick, n, y, at, q);
    const cq = make(n, 0);
    for (let i = 0; i < n; i++) pick(i, y, at, cq);
    check("pick", q, cq, n);

    // one local index, two arrays gathered by it
    const z = make(n, 5);
    const idx: int[] = [];
    for (let i = 0; i < n; i++) idx.push((i * 11) % n);
    const r = make(n, 0);
    npuLaunch(pair, n, y, z, idx, r);
    const cr = make(n, 0);
    for (let i = 0; i < n; i++) pair(i, y, z, idx, cr);
    check("pair", r, cr, n);

    const half = make(n, 0);
    for (let i = 0; i < n; i++) half[i] = <f16>((i * 11) % n);
    const s = make(n, 0);
    npuLaunch(pairHalf, n, y, z, half, s);
    const cs = make(n, 0);
    for (let i = 0; i < n; i++) pairHalf(i, y, z, half, cs);
    check("pair f16", s, cs, n);

    // -1 and n as "none": each guarded by a mask of the index's values; past 2048 too
    const some: int[] = [];
    for (let i = 0; i < big; i++) some.push(i % 3 == 0 ? -1 : i % 3 == 1 ? big : big - 1 - i);
    const g = make(big, 0);
    npuLaunch(lookup, big, x, some, g, big);
    const cg = make(big, 0);
    for (let i = 0; i < big; i++) lookup(i, x, some, cg, big);
    check("lookup", g, cg, big);

    const far: number[] = [];
    for (let i = 0; i < n; i++) far.push(i % 2 == 0 ? n + i : (i * 5) % n);
    const w = make(n, 0);
    npuLaunch(within, n, y, far, w, n);
    const cw = make(n, 0);
    for (let i = 0; i < n; i++) within(i, y, far, cw, n);
    check("within", w, cw, n);

    if (bad == 0) print("npu index: ok");
}
