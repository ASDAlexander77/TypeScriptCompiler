// npuLaunch's kernels reading an int[] at other elements than i (docs/npu.md, "Neighbours and the index"): a sparse
// matrix (rows from start[i] to start[i + 1], columns col[...]) by a vector, neighbours in an int[] and a number[],
// guarded at the ends, an index of an index, an Int32Array, and ints of parameters and loops past an f16's 2048,
// against the same kernels on the CPU

@kernel
function multiply(i: int, start: int[], col: int[], val: f16[], x: f16[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k < start[i + 1] - start[i] && k < 8; k++) {
        const at = start[i] + k;
        s += val[at] * x[col[at]];
    }
    out[i] = s;
}

@kernel
function steps(i: int, idx: int[], at: number[], out: f16[], n: int) {
    out[i] = i > 0 && i < n - 1 ? idx[i + 1] - idx[i - 1] : at[(i * 7) % n];
}

@kernel
function twice(i: int, x: f16[], idx: Int32Array, out: f16[]) {
    out[i] = x[idx[idx[i]]] + idx[0];
}

@kernel
function grown(i: int, x: f16[], out: f16[], w: int, count: int) {
    let p = w;
    p = p * 3;
    p += w * w - 1;
    let q = 1;
    for (let k = 0; k < count && k < 9; k++) {
        q = q * 3;
    }
    out[i] = x[i] > 100 ? p : q;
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
    const n = 3000;
    const x: f16[] = [];
    const start: int[] = [];
    const col: int[] = [];
    const val: f16[] = [];
    const idx: int[] = [];
    const at: number[] = [];
    const ints = new Int32Array(n);
    for (let i = 0; i < n; i++) {
        x.push(<f16>((i * 7) % 251));
        start.push(col.length);
        // rows of 0 to 8 elements
        for (let k = 0; k < (i * 5) % 9; k++) {
            col.push((i * 31 + k * 977) % n);
            val.push(<f16>(k % 4 - 1));
        }
        idx.push((i * 1013) % n);
        at.push(i * 0.75);
        ints[i] = n - 1 - i;
    }
    start.push(col.length);
    const got = zeros(n), want = zeros(n);

    npuLaunch(multiply, n, start, col, val, x, got);
    for (let i = 0; i < n; i++) multiply(i, start, col, val, x, want);
    check("multiply", got, want, n);

    npuLaunch(steps, n, idx, at, got, n);
    for (let i = 0; i < n; i++) steps(i, idx, at, want, n);
    check("steps", got, want, n);

    npuLaunch(twice, n, x, ints, got);
    for (let i = 0; i < n; i++) twice(i, x, ints, want);
    check("twice", got, want, n);

    for (let count = 0; count < 10; count += 3) {
        npuLaunch(grown, n, x, got, 47 + count, count);
        for (let i = 0; i < n; i++) grown(i, x, want, 47 + count, count);
        check("grown", got, want, n);
    }

    if (bad == 0) print("npu sparse: ok");
}
