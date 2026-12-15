// npuLaunch's kernels that read other elements than their own (docs/npu.md, "Neighbours and the index"): x[i + k]
// (an input window, 0 outside the array) and the index compared with bounds (an exact 0/1 mask), against the same
// kernels on the CPU: guarded stencils, a read of x[n] in a longer array, a run-time offset, masks past f16's
// 2048, and a shifted read in a group of calls

@kernel
function smooth(i: int, x: f16[], out: f16[], n: int) {
    if (i > 0 && i < n - 1) {
        out[i] = (x[i - 1] + 2 * x[i] + x[i + 1]) * 0.25;
    } else {
        out[i] = x[i];
    }
}

@kernel
function forward(i: int, x: f16[], out: f16[]) {
    out[i] = x[i + 1] - x[i];
}

@kernel
function vertical(i: int, x: f16[], out: f16[], w: int, n: int) {
    out[i] = i >= w && i < n - w ? x[i - w] + x[i + w] : 0;
}

@kernel
function marks(i: int, out: f16[], from: int) {
    out[i] = i >= from ? 1 : (i == 7 ? 2 : 0);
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

    // a guarded 3-point stencil
    const s = make(n, 0);
    npuLaunch(smooth, n, x, s, n);
    const cs = make(n, 0);
    for (let i = 0; i < n; i++) smooth(i, x, cs, n);
    check("smooth", s, cs, n);

    // unguarded, n one less than the array: x[n] is the array's last element
    const f = make(n, 0);
    npuLaunch(forward, n - 1, x, f);
    const cf = make(n, 0);
    for (let i = 0; i < n - 1; i++) forward(i, x, cf);
    check("forward", f, cf, n);

    // a run-time offset: an 8 x 8 grid's rows above and below
    const v = make(n, 0);
    npuLaunch(vertical, n, x, v, 8, n);
    const cv = make(n, 0);
    for (let i = 0; i < n; i++) vertical(i, x, cv, 8, n);
    check("vertical", v, cv, n);

    // masks past 2048, where an f16 index would round
    const big = 5000;
    const m = make(big, 0);
    npuLaunch(marks, big, m, 4097);
    const cm = make(big, 0);
    for (let i = 0; i < big; i++) marks(i, cm, 4097);
    check("marks", m, cm, big);

    // a shifted read in a group: the calls before it have run
    const d = make(n, 0);
    const ds = make(n, 0);
    npuLaunch(double, n, x, d);
    npuLaunch(smooth, n, d, ds, n);
    npuLaunch(double, n, ds, d);
    const cd = make(n, 0);
    const cds = make(n, 0);
    for (let i = 0; i < n; i++) double(i, x, cd);
    for (let i = 0; i < n; i++) smooth(i, cd, cds, n);
    for (let i = 0; i < n; i++) double(i, cds, cd);
    check("group ds", ds, cds, n);
    check("group d", d, cd, n);

    if (bad == 0) print("npu stencils: ok");
}
