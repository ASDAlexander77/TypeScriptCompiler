// npuLaunch's kernels using an int[]'s or number[]'s element as a value (docs/npu.md, "Neighbours and the index"):
// x[i] + idx[i], through a local that is an index too, idx[i] and i in one index (x[idx[i] + i]) or comparison,
// fractions, a typed array, an int assigned again, and in calls one after another, past an f16's 2048, against the
// same kernels on the CPU

@kernel
function add(i: int, x: f16[], idx: int[], out: f16[]) {
    out[i] = x[i] + idx[i];
}

@kernel
function both(i: int, x: f16[], idx: int[], out: f16[], n: int) {
    const j = idx[i];
    out[i] = j >= 0 && j < n ? x[j] + j % 7 : -1;
}

@kernel
function shifted(i: int, x: f16[], step: int[], out: f16[]) {
    out[i] = step[i] < i ? x[i - step[i]] : x[step[i] + i];
}

@kernel
function fraction(i: int, x: f16[], at: number[], out: f16[]) {
    const j: int = at[i];
    const part = at[i] - Math.floor(at[i]);
    out[i] = part > 0.5 ? x[j * 2] : part;
}

@kernel
function typed(i: int, x: f16[], idx: Int32Array, out: f16[], w: int) {
    let j = idx[i];
    j = j * 2 + i;
    out[i] = j % w == 0 ? x[idx[i]] : j / w;
}

function half(v: number) {
    return Math.floor(v / 2);
}

@kernel
function called(i: int, idx: int[], out: f16[]) {
    out[i] = half(idx[i]);
}

@kernel
function chosen(i: int, x: f16[], idx: int[], out: f16[]) {
    let j = idx[i];
    if (x[i] > 100) {
        j = i;
    }
    out[i] = j;
}

@kernel
function compared(i: int, big: f16[], idx: int[], out: f16[]) {
    out[i] = idx[i] < big[i] ? 1 : idx[i] == big[i] ? 2 : i > big[i] ? 3 : 4;
}

@kernel
function remainder(i: int, idx: int[], out: f16[]) {
    out[i] = idx[i] != 0 ? i % idx[i] : 0;
}

@kernel
function typed64(i: int, x: f16[], at: Float64Array, out: f16[]) {
    out[i] = x[i] > 100 ? at[i] * 3 : x[at[i] + i % 2];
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
    const n = 9000;
    const x: f16[] = [];
    const idx: int[] = [];
    const holes: int[] = [];
    const step: int[] = [];
    const at: number[] = [];
    const ints = new Int32Array(n);
    for (let i = 0; i < n; i++) {
        x.push(<f16>((i * 7) % 251));
        idx.push((i * 1013) % n);
        holes.push(i % 5 == 0 ? -1 : i % 5 == 1 ? n : (i * 37) % n);
        step.push(i < 4000 ? (i * 11) % 4000 : (i * 11) % 1000);
        at.push((i * 0.37) % 4000);
        ints[i] = n - 1 - i;
    }
    const got = zeros(n), want = zeros(n);

    npuLaunch(add, n, x, idx, got);
    for (let i = 0; i < n; i++) add(i, x, idx, want);
    check("add", got, want, n);

    npuLaunch(both, n, x, holes, got, n);
    for (let i = 0; i < n; i++) both(i, x, holes, want, n);
    check("both", got, want, n);

    npuLaunch(shifted, n, x, step, got);
    for (let i = 0; i < n; i++) shifted(i, x, step, want);
    check("shifted", got, want, n);

    npuLaunch(fraction, n, x, at, got);
    for (let i = 0; i < n; i++) fraction(i, x, at, want);
    check("fraction", got, want, n);

    npuLaunch(typed, n, x, ints, got, 3);
    for (let i = 0; i < n; i++) typed(i, x, ints, want, 3);
    check("typed", got, want, n);

    npuLaunch(called, n, idx, got);
    for (let i = 0; i < n; i++) called(i, idx, want);
    check("called", got, want, n);

    npuLaunch(chosen, n, x, idx, got);
    for (let i = 0; i < n; i++) chosen(i, x, idx, want);
    check("chosen", got, want, n);

    // an int and an f16 compared, both past 2048
    const big: f16[] = [];
    for (let i = 0; i < n; i++) big.push(<f16>(idx[i] + i % 5 - 2));
    npuLaunch(compared, n, big, idx, got);
    for (let i = 0; i < n; i++) compared(i, big, idx, want);
    check("compared", got, want, n);

    const some: int[] = [];
    for (let i = 0; i < n; i++) some.push(i % 4);
    npuLaunch(remainder, n, some, got);
    for (let i = 0; i < n; i++) remainder(i, some, want);
    check("remainder", got, want, n);

    const at64 = new Float64Array(n);
    for (let i = 0; i < n; i++) at64[i] = (i * 0.37) % 4000;
    npuLaunch(typed64, n, x, at64, got);
    for (let i = 0; i < n; i++) typed64(i, x, at64, want);
    check("typed64", got, want, n);

    // calls one after another: the second reads, at indices of both, what the first wrote
    const mid = zeros(n), wantMid = zeros(n);
    npuLaunch(add, n, x, idx, mid);
    npuLaunch(shifted, n, mid, step, got);
    for (let i = 0; i < n; i++) add(i, x, idx, wantMid);
    for (let i = 0; i < n; i++) shifted(i, wantMid, step, want);
    check("group's first", mid, wantMid, n);
    check("group's second", got, want, n);

    if (bad == 0) print("npu index values: ok");
}
