// npuLaunch's gathers by a scaled and offset index of an int[] or number[] (docs/npu.md, "Neighbours and the index"):
// rows of a table, `table[idx[i] * width + k]`, also through a local, in a loop, past an f16's 2048, guarded, by a
// number[]'s fractions, and by an Int32Array (a part of one too) and a Float64Array, against the same kernels on the CPU

const width = 4;

@kernel
function rowSum(i: int, table: f16[], row: int[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k < 4; k++) {
        s += table[row[i] * 4 + k];
    }
    out[i] = s;
}

@kernel
function rowLocal(i: int, table: f16[], row: int[], out: f16[], w: int, n: int) {
    const r = row[i];
    const at = (r + 1) * w;
    out[i] = r >= 0 && r < n - 1 ? table[at] - table[at + 3] : -1;
}

@kernel
function backwards(i: int, table: f16[], row: int[], out: f16[], last: number) {
    out[i] = table[last - row[i] * 2];
}

@kernel
function fraction(i: int, table: f16[], at: number[], out: f16[]) {
    out[i] = table[at[i] * 2.5 + 0.75];
}

@kernel
function half(i: int, table: f16[], row: int[], out: f16[], s: int) {
    out[i] = table[row[i] * 1.5 + 0.5] * s;
}

@kernel
function typed64(i: int, table: f16[], at: Float64Array, out: f16[]) {
    out[i] = table[at[i] * 3 + 1];
}

@kernel
function typed(i: int, table: f16[], row: Int32Array, out: f16[]) {
    const r = row[i];
    out[i] = r >= 0 ? table[r * 4 + 1] : 0;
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
    const rows = 3000;
    const table: f16[] = [];
    for (let i = 0; i < rows * width; i++) table.push(<f16>((i * 7) % 251));

    const n = 3000;
    const row: int[] = [];
    const holes: int[] = [];
    const at: number[] = [];
    const ints = new Int32Array(n);
    for (let i = 0; i < n; i++) {
        row.push((i * 1013) % rows);
        holes.push(i % 5 == 0 ? -1 : i % 5 == 1 ? rows - 1 : (i * 37) % rows);
        at.push(i * 1.3);
        ints[i] = i % 4 == 0 ? -1 : rows - 1 - i;
    }

    const a = zeros(n), ca = zeros(n);
    npuLaunch(rowSum, n, table, row, a);
    for (let i = 0; i < n; i++) rowSum(i, table, row, ca);
    check("rowSum", a, ca, n);

    const b = zeros(n), cb = zeros(n);
    npuLaunch(rowLocal, n, table, holes, b, width, rows);
    for (let i = 0; i < n; i++) rowLocal(i, table, holes, cb, width, rows);
    check("rowLocal", b, cb, n);

    const c = zeros(n), cc = zeros(n);
    npuLaunch(backwards, n, table, row, c, rows * width - 1);
    for (let i = 0; i < n; i++) backwards(i, table, row, cc, rows * width - 1);
    check("backwards", c, cc, n);

    const d = zeros(n), cd = zeros(n);
    npuLaunch(fraction, n, table, at, d);
    for (let i = 0; i < n; i++) fraction(i, table, at, cd);
    check("fraction", d, cd, n);

    const e = zeros(n), ce = zeros(n);
    npuLaunch(typed, n, table, ints, e);
    for (let i = 0; i < n; i++) typed(i, table, ints, ce);
    check("typed", e, ce, n);

    // a view of the Int32Array from element 1001
    const m = 1500;
    const part = ints.subarray(1001);
    const f = zeros(n), cf = zeros(n);
    npuLaunch(typed, m, table, part, f);
    for (let i = 0; i < m; i++) typed(i, table, part, cf);
    check("subarray", f, cf, m);

    const at64 = new Float64Array(n);
    for (let i = 0; i < n; i++) at64[i] = i * 1.3;
    const g = zeros(n), cg = zeros(n);
    npuLaunch(typed64, n, table, at64, g);
    for (let i = 0; i < n; i++) typed64(i, table, at64, cg);
    check("typed64", g, cg, n);

    // an int parameter given a fraction: 2, as on the CPU
    const h = zeros(n), ch = zeros(n);
    npuLaunch(half, n, table, row, h, 2.5);
    for (let i = 0; i < n; i++) half(i, table, row, ch, 2.5);
    check("half", h, ch, n);

    if (bad == 0) print("npu rows: ok");
}
