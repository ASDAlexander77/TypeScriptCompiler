// npuLaunch's kernels calling functions of the program (docs/npu.md, "Calls"): each call's body inlined into the
// graph, its parameters given the arguments' values, against the same kernels on the CPU: a helper of one value, one
// of two with locals and an if, one calling another, one with a loop, and a helper named parameter i (its own)

function square(v: f16) {
    return v * v;
}

function clamp(v: f16, lo: f16, hi: f16) {
    let r = v;
    if (r < lo) {
        r = lo;
    }
    if (r > hi) {
        r = hi;
    }
    return r;
}

function smoothstep(v: f16) {
    const t = clamp(v * 0.125, 0, 1);
    return square(t) * (3 - 2 * t);
}

function horner(t: f16) {
    let p: f16 = 0;
    for (let k = 3; k >= 0; k--) {
        p = p * t + (k + 1);
    }
    return p;
}

function own(i: f16) {
    return i + 1;
}

@kernel
function apply(i: int, x: f16[], out: f16[], lo: number) {
    out[i] = clamp(square(x[i]) - 10, lo, 20) + smoothstep(x[i]) + horner(x[i] * 0.25) + own(x[i]);
}

function make(n: int, k: int) {
    const x: f16[] = [];
    for (let i = 0; i < n; i++) x.push(<f16>((((i * k) % 37) - 12) * 0.75));
    return x;
}

let bad = 0;

// f16 sums of several terms may round one step apart: within 2^-10 of the value
function near(what: string, got: f16[], want: f16[], n: int) {
    for (let i = 0; i < n; i++) {
        const d = <number>got[i] - <number>want[i];
        const a = <number>want[i] < 0 ? -<number>want[i] : <number>want[i];
        if (d > a / 1024 + 0.001 || -d > a / 1024 + 0.001) {
            print(what, "element", i, "is", got[i], "not", want[i]);
            bad++;
            return;
        }
    }
}

function main() {
    const n = 64;
    const x = make(n, 3);
    const out = make(n, 0);
    npuLaunch(apply, n, x, out, -5);
    const cout = make(n, 0);
    for (let i = 0; i < n; i++) apply(i, x, cout, -5);
    near("apply", out, cout, n);

    if (bad == 0) print("npu calls: ok");
}
