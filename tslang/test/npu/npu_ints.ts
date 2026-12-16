// npuLaunch's kernels computing with ints past an f16's 2048 (docs/npu.md, "Loops"; #1534): changed by ifs on an
// array's value, on a parameter and on the index, by ?:, by nested ifs and by loops, then used in more arithmetic,
// against the same kernels on the CPU

@kernel
function branched(i: int, x: f16[], out: f16[], w: int) {
    let p = w;
    if (x[i] > 100) {
        p = p * 3;
        if (x[i] > 200) p += 1001;
    } else {
        p = 1001;
    }
    p = p * 7 - w;
    let q = x[i] > 50 ? 333 : w;
    q = q * 11;
    p -= q;
    out[i] = x[i] > 150 ? p : q;
}

@kernel
function known(i: int, x: f16[], out: f16[], w: int) {
    let p = w;
    if (w > 40) p = p * 3 + 2;
    if (i % 3 == 0) p = p + i;
    p = p * 5;
    out[i] = x[i] > 3 ? p : -p;
}

@kernel
function looped(i: int, x: f16[], out: f16[], w: int, count: int) {
    let p = w;
    for (let k = 0; k < count && k < 6; k++) {
        p = p * 3 - k;
        if (x[i] > 125) p += 7;
    }
    p = p * 2 + 1;
    out[i] = x[i] > 60 ? p : 0;
}

// counts: of 2^16 values if each way were made
@kernel
function counted(i: int, x: f16[], out: f16[]) {
    let hits = 0;
    let runs = 0;
    for (let k = 0; k < 16; k++) {
        if (x[i + k] > 125) {
            hits += 1;
            runs = runs + 1;
        } else {
            runs = 0;
        }
    }
    const score = hits * 100 - runs;
    out[i] = x[i] > 60 ? hits * 1001 : score;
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
    const n = 1000;
    const x: f16[] = [], got: f16[] = [], want: f16[] = [];
    for (let i = 0; i < n; i++) {
        x.push(<f16>((i * 7) % 251));
        got.push(0);
        want.push(0);
    }

    for (let w = 37; w < 50; w += 4) {
        npuLaunch(branched, n, x, got, w);
        for (let i = 0; i < n; i++) branched(i, x, want, w);
        check("branched", got, want, n);

        npuLaunch(known, n, x, got, w);
        for (let i = 0; i < n; i++) known(i, x, want, w);
        check("known", got, want, n);
    }

    npuLaunch(counted, n, x, got);
    for (let i = 0; i < n - 16; i++) counted(i, x, want);
    check("counted", got, want, n - 16);

    for (let count = 0; count < 6; count += 2) {
        npuLaunch(looped, n, x, got, 23, count);
        for (let i = 0; i < n; i++) looped(i, x, want, 23, count);
        check("looped", got, want, n);
    }

    if (bad == 0) print("npu ints: ok");
}
