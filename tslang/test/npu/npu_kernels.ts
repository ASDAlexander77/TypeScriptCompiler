// npuLaunch (docs/npu.md): element-wise @kernels run on the NPU, each one graph - its locals inlined, its ifs made
// selects, each array it writes a result - checked against the same kernels called on the CPU for every element. And
// npuRun's arrows with comparisons, && || ! and ? :. The NPU computes in f16: the check allows 1% of |value| (at least
// 1) plus 0.004. Needs an NPU: run by hand (test/npu/CMakeLists.txt compiles it only). It prints `npu kernels: ok`.
//
//   tslang --emit=exe npu_kernels.ts -o npu_kernels.exe     (or tslang --emit=jit npu_kernels.ts; any -mm)

// a select with a number argument
@kernel
function blend(i: int, a: f16[], b: f16[], out: f16[], scale: number) {
    out[i] = a[i] > 0 ? a[i] * scale + b[i] : b[i];
}

// locals reassigned in branches, nested ifs, an array written in place and two more written, && || !
@kernel
function clampSteps(i: int, x: f16[], lo: f16[], hi: f16[]) {
    let v = x[i] * 2;
    if (v < -1) {
        v = -1;
        lo[i] = 1;
    } else {
        lo[i] = 0;
        if (v > 1 && !(x[i] == 0.75)) {
            v = 1;
        }
    }
    hi[i] = Math.sqrt(Math.abs(v)) + (x[i] >= 0.5 || x[i] <= -0.5 ? 1 : 0);
    x[i] = v;
}

// op=, Math.max / min / exp, an int argument, an array written only in one branch (elsewhere it keeps its elements)
@kernel
function accumulate(i: int, acc: f16[], x: f16[], flags: f16[], k: int) {
    acc[i] += x[i] * k;
    acc[i] *= 0.5;
    const e = Math.exp(Math.min(x[i], 1));
    if (Math.max(x[i], 0) > 0.25) {
        flags[i] = e;
    }
}

// 1 or 0
@kernel
function positive(i: int, x: f16[], out: f16[]) {
    out[i] = x[i] > 0 ? 1 : 0;
}

function halvesOf(n: int, seed: int): f16[] {
    const result: f16[] = [];
    for (let i = 0; i < n; i++) {
        const v: number = ((i * 7 + seed) % 13) / 6.0 - 1.0;
        result.push(v as f16);
    }
    return result;
}

function near(a: number, b: number): boolean {
    return Math.abs(a - b) <= 0.01 * Math.max(1, Math.abs(b)) + 0.004;
}

function differences(what: string, gpu: f16[], cpu: f16[], n: int): int {
    let bad = 0;
    for (let i = 0; i < n; i++) {
        if (!near(gpu[i], cpu[i])) {
            if (bad < 3) {
                print(what, i, gpu[i], cpu[i]);
            }
            bad++;
        }
    }
    return bad;
}

function main() {
    const n: int = 1000;
    let bad = 0;

    const a = halvesOf(n, 1);
    const b = halvesOf(n, 5);
    const out = halvesOf(n, 0);
    const cpu = halvesOf(n, 0);
    npuLaunch(blend, n, a, b, out, 1.5);
    for (let i = 0; i < n; i++) blend(i, a, b, cpu, 1.5);
    bad += differences("blend", out, cpu, n);

    const x = halvesOf(n, 3);
    const xc = halvesOf(n, 3);
    const lo = halvesOf(n, 0);
    const loc = halvesOf(n, 0);
    const hi = halvesOf(n, 0);
    const hic = halvesOf(n, 0);
    npuLaunch(clampSteps, n, x, lo, hi);
    for (let i = 0; i < n; i++) clampSteps(i, xc, loc, hic);
    bad += differences("clamp x", x, xc, n) + differences("clamp lo", lo, loc, n) + differences("clamp hi", hi, hic, n);

    const acc = halvesOf(n, 2);
    const accc = halvesOf(n, 2);
    const flags = halvesOf(n, 4);
    const flagsc = halvesOf(n, 4);
    const k: int = 3;
    npuLaunch(accumulate, n, acc, x, flags, k);
    for (let i = 0; i < n; i++) accumulate(i, accc, xc, flagsc, k);
    bad += differences("acc", acc, accc, n) + differences("flags", flags, flagsc, n);

    // a Float16Array, and fewer elements than the arrays hold: the rest kept
    const t = new Float16Array(n);
    const tc = new Float16Array(n);
    for (let i = 0; i < n; i++) {
        t[i] = 7;
        tc[i] = 7;
    }
    npuLaunch(positive, 600, x, t);
    for (let i = 0; i < 600; i++) {
        tc[i] = xc[i] > 0 ? 1 : 0;
    }
    for (let i = 0; i < n; i++) {
        if (!near(t[i], tc[i])) {
            if (bad < 3) print("positive", i, t[i], tc[i]);
            bad++;
        }
    }

    // npuRun with a select: relu6 of x·1 + b, by comparisons
    const r: f16[] = halvesOf(n, 0);
    npuRun(r, (p, q) => (p + q < 0 ? 0 : p + q > 0.5 ? 0.5 : p + q), [a, n], [b, n]);
    let rbad = 0;
    for (let i = 0; i < n; i++) {
        const s: number = a[i] + b[i];
        const want = s < 0 ? 0 : s > 0.5 ? 0.5 : s;
        if (!near(r[i], want)) rbad++;
    }
    bad += rbad;

    // a condition left as npuRun's result: 1 or 0
    const c: f16[] = halvesOf(n, 0);
    npuRun(c, (p) => p > 0 && p < 0.5, [a, n]);
    for (let i = 0; i < n; i++) {
        const want = a[i] > 0 && a[i] < 0.5 ? 1 : 0;
        if (c[i] != want) {
            if (bad < 3) print("condition", i, c[i], want);
            bad++;
        }
    }

    print(bad == 0 ? "npu kernels: ok" : "npu kernels: wrong " + bad);
}
