// npuLaunch's kernels using their index as a value (docs/npu.md, "The index as a value"): i / n, i % w,
// Math.floor(i / w), comparisons of them, elements at an index made so (a transpose, squares), through locals, loops
// and a called function, over 70000 elements (past an f16's 2048 and its 65504), against the same kernels on the CPU

@kernel
function ramp(i: int, out: f16[], n: int) {
    out[i] = i / n;
}

@kernel
function twice(i: int, out: f16[]) {
    out[i] = i * 2;
}

@kernel
function cell(i: int, x: f16[], out: f16[], w: int) {
    const row = Math.floor(i / w);
    const col = i % w;
    out[i] = (row + col) % 2 == 0 ? x[i] : row > 100 ? col : -1;
}

@kernel
function transpose(i: int, x: f16[], out: f16[], w: int, h: int) {
    const row = Math.floor(i / h);
    const col = i % h;
    out[i] = x[col * w + row];
}

@kernel
function squares(i: int, x: f16[], out: f16[], n: int) {
    out[i] = i * i < n ? x[i * i] : x[n - 1];
}

@kernel
function wave(i: int, out: f16[], n: int, scale: f16) {
    let s: f16 = 0;
    for (let k = 1; k < 4; k++) {
        s += Math.sin(i * k / 100) > 0.5 ? scale : 0;
    }
    out[i] = s;
}

@kernel
function rounded(i: int, x: f16[], out: f16[], s: f16) {
    const j: int = i / 3;
    out[i] = i * s > 4096 ? x[j] : x[i * s];
}

function middle(t: number) {
    return Math.floor(t * 8) / 8;
}

@kernel
function steps(i: int, out: f16[], n: int) {
    const t = i / n;
    out[i] = middle(t);
}

@kernel
function counted(i: int, x: f16[], out: f16[], w: int) {
    let p = i;
    for (let k = 0; k < 3; k++) {
        p = p * 2 + k;
    }
    p -= i;
    let q = 1;
    if (x[i] > 100) {
        q = 2;
    }
    out[i] = w != 0 && i % w == 1 ? p : q * x[i];
}

@kernel
function times(i: int, x: f16[], out: f16[]) {
    out[i] = i * x[i] + x[0];
}

@kernel
function float32(i: int, x: f16[], out: f16[], s: float) {
    const t: float = i / 3;
    out[i] = i * s < 1000 ? x[i * s] : t;
}

@kernel
function filter(i: int, x: f16[], taps: f16[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k < 3; k++) {
        s += taps[k] * x[i];
    }
    out[i] = s;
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

function zeros(n: int) {
    const x: f16[] = [];
    for (let i = 0; i < n; i++) x.push(0);
    return x;
}

function main() {
    const w = 280;
    const h = 250;
    const n = w * h;
    const x: f16[] = [];
    for (let i = 0; i < n; i++) x.push(<f16>((i * 7) % 251));
    const got = zeros(n), want = zeros(n);

    npuLaunch(ramp, n, got, n);
    for (let i = 0; i < n; i++) ramp(i, want, n);
    check("ramp", got, want, n);

    npuLaunch(twice, n, got);
    for (let i = 0; i < n; i++) twice(i, want);
    check("twice", got, want, n);

    npuLaunch(cell, n, x, got, w);
    for (let i = 0; i < n; i++) cell(i, x, want, w);
    check("cell", got, want, n);

    npuLaunch(transpose, n, x, got, w, h);
    for (let i = 0; i < n; i++) transpose(i, x, want, w, h);
    check("transpose", got, want, n);

    // (i * i fits an int: up to 46340)
    const m = 46000;
    npuLaunch(squares, m, x, got, n);
    for (let i = 0; i < m; i++) squares(i, x, want, n);
    check("squares", got, want, m);

    npuLaunch(wave, n, got, n, 0.5);
    for (let i = 0; i < n; i++) wave(i, want, n, 0.5);
    check("wave", got, want, n);

    npuLaunch(rounded, n, x, got, 1);
    for (let i = 0; i < n; i++) rounded(i, x, want, 1);
    check("rounded", got, want, n);

    npuLaunch(steps, n, got, n);
    for (let i = 0; i < n; i++) steps(i, want, n);
    check("steps", got, want, n);

    npuLaunch(counted, n, x, got, 3);
    for (let i = 0; i < n; i++) counted(i, x, want, 3);
    check("counted", got, want, n);

    // w 0: i % w is computed for every element, though the kernel guards it
    npuLaunch(counted, n, x, got, 0);
    for (let i = 0; i < n; i++) counted(i, x, want, 0);
    check("counted by 0", got, want, n);

    // (below 65504: past it i is Infinity, and 0 times it NaN, here as on the CPU)
    npuLaunch(times, 30000, x, got);
    for (let i = 0; i < 30000; i++) times(i, x, want);
    check("times", got, want, 30000);

    npuLaunch(float32, n, x, got, 0.3);
    for (let i = 0; i < n; i++) float32(i, x, want, 0.3);
    check("float32", got, want, n);

    const taps: f16[] = [0.25, 0.5, 2];
    npuLaunch(filter, n, x, taps, got);
    for (let i = 0; i < n; i++) filter(i, x, taps, want);
    check("filter", got, want, n);

    // calls one after another: the second reads, at indices made so, what the first wrote
    const mid = zeros(n), wantMid = zeros(n);
    npuLaunch(cell, n, x, mid, w);
    npuLaunch(transpose, n, mid, got, w, h);
    for (let i = 0; i < n; i++) cell(i, x, wantMid, w);
    for (let i = 0; i < n; i++) transpose(i, wantMid, want, w, h);
    check("group's first", mid, wantMid, n);
    check("group's second", got, want, n);

    if (bad == 0) print("npu values: ok");
}
