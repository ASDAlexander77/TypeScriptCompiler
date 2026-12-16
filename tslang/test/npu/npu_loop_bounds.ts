// npuLaunch's kernels with loops bounded by a parameter (docs/npu.md, "Loops"): one the launch gives a constant, and
// one known only when the program runs, with the most passes it may make (`k < taps && k < 8`), by the index's and an
// int[]'s own bound, nested, counted down, and of 0 passes, against the same kernels on the CPU

@kernel
function filter(i: int, x: f16[], taps: f16[], out: f16[], count: int, n: int) {
    let s: f16 = 0;
    for (let k = 0; k < count && k < 8; k++) {
        if (i + k < n) {
            s += x[i + k] * taps[k];
        }
    }
    out[i] = s;
}

@kernel
function fixed(i: int, x: f16[], out: f16[], count: int) {
    let s: f16 = 0;
    for (let k = 0; k < count; k++) {
        s = s * 2 + x[i];
    }
    out[i] = s;
}

@kernel
function triangle(i: int, x: f16[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k <= i && k < 6; k++) {
        s += x[i - k];
    }
    out[i] = s;
}

@kernel
function rows(i: int, x: f16[], first: int[], length: int[], out: f16[]) {
    let s: f16 = 0;
    for (let k = 0; k < length[i] && k < 5; k++) {
        s += x[first[i] + k];
    }
    out[i] = s;
}

@kernel
function nested(i: int, x: f16[], out: f16[], a: int, b: number) {
    let s: f16 = 0;
    let passes = 0;
    for (let j = 3; j > a && j > -2; j--) {
        for (let k = 0; k < b + j && k < 4; k++) {
            s += x[i] * k + j;
            passes += 1;
        }
    }
    out[i] = s + passes;
}

@kernel
function grown(i: int, x: f16[], count: int) {
    let p = 1;
    for (let k = 0; k < 8; k++) {
        p = p * 3;
    }
    for (let k = 0; k < count && k < 4; k++) {
        x[i] = x[i] * (k + 2);
    }
    x[i] = x[i] + p;
}

function sum(v: f16, c: number) {
    let s: f16 = 0;
    for (let k = 0; k < c && k < 4; k++) {
        s += v * k;
    }
    return s;
}

@kernel
function called(i: int, x: f16[], out: f16[], count: int) {
    out[i] = sum(x[i], count) + sum(x[i], 2);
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
    const first: int[] = [];
    const length: int[] = [];
    for (let i = 0; i < n; i++) {
        x.push(<f16>((i * 7) % 13));
        first.push((i * 1013) % (n - 8));
        length.push(i % 7 - 1);
    }
    const taps: f16[] = [1, 2, 0.5, 4, 1, 0.25, 3, 1];
    const got = zeros(n), want = zeros(n);

    // 0 to 10 taps: the kernel takes 8 at most
    for (let count = 0; count <= 10; count += 2) {
        npuLaunch(filter, n, x, taps, got, count, n);
        for (let i = 0; i < n; i++) filter(i, x, taps, want, count, n);
        check("filter", got, want, n);
    }

    const five = 5;
    npuLaunch(fixed, n, x, got, 3);
    for (let i = 0; i < n; i++) fixed(i, x, want, 3);
    check("fixed 3", got, want, n);
    npuLaunch(fixed, n, x, got, five);
    for (let i = 0; i < n; i++) fixed(i, x, want, five);
    check("fixed five", got, want, n);

    npuLaunch(triangle, n, x, got);
    for (let i = 0; i < n; i++) triangle(i, x, want);
    check("triangle", got, want, n);

    npuLaunch(rows, n, x, first, length, got);
    for (let i = 0; i < n; i++) rows(i, x, first, length, want);
    check("rows", got, want, n);

    for (let a = -3; a < 4; a += 2) {
        npuLaunch(nested, n, x, got, a, a * 0.5);
        for (let i = 0; i < n; i++) nested(i, x, want, a, a * 0.5);
        check("nested", got, want, n);
    }

    for (let count = 0; count < 5; count++) {
        const g: f16[] = [], cg: f16[] = [];
        for (let i = 0; i < n; i++) { g.push(x[i]); cg.push(x[i]); }
        npuLaunch(grown, n, g, count);
        for (let i = 0; i < n; i++) grown(i, cg, count);
        check("grown", g, cg, n);

        npuLaunch(called, n, x, got, count);
        for (let i = 0; i < n; i++) called(i, x, want, count);
        check("called", got, want, n);

        // calls one after another: the second's loop reads what the first wrote
        const mid = zeros(n), wantMid = zeros(n);
        npuLaunch(called, n, x, mid, count);
        npuLaunch(filter, n, mid, taps, got, count, n);
        for (let i = 0; i < n; i++) called(i, x, wantMid, count);
        for (let i = 0; i < n; i++) filter(i, wantMid, taps, want, count, n);
        check("group's first", mid, wantMid, n);
        check("group's second", got, want, n);
    }

    if (bad == 0) print("npu loop bounds: ok");
}
