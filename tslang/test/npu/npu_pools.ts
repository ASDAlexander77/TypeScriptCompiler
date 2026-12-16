// npuRun's poolings, symmetric pads, linear resizes, convolutions with a stride along the depth and batched products,
// against the CPU, at sizes the NPU's compiler gets wrong with no error, or refuses, when they are sent as they are.
// test/fuzz/npu_fuzz.py found them. Needs an NPU: run by hand.

function made(n: int, a: int, m: int, low: number): f16[] {
    const r: f16[] = [];
    let s = 0;
    for (let i = 0; i < n; i++) {
        r.push(<f16>(s / (m * 1.0) + low));
        s = (s + a) % m;
    }
    return r;
}

function zeros(n: int): f16[] {
    const r: f16[] = [];
    for (let i = 0; i < n; i++) r.push(0);
    return r;
}

function at(a: f16[], i: int): number {
    const v: number = a[i];
    return v;
}

let bad = 0;

function check(what: string, got: f16[], want: f16[]) {
    let worst = 0.0;
    let wrong = 0;
    for (let i = 0; i < want.length; i++) {
        const e = Math.abs(at(got, i) - at(want, i));
        if (!(e < 0.01)) wrong++;
        if (e > worst) worst = e;
    }
    print(what, wrong == 0 ? "ok" : "WRONG", worst);
    if (wrong > 0) bad++;
}

// [planes, h, w] pooled, the pads 0s that a maximum does not see and an average does not count
function pooled(x: f16[], planes: int, h: int, w: int, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int,
    largest: boolean): f16[] {
    const r: f16[] = [];
    for (let p = 0; p < planes; p++)
        for (let i = -ph; i + kh <= h + ph; i += sh)
            for (let j = -pw; j + kw <= w + pw; j += sw) {
                let most = -1000.0;
                let sum = 0.0;
                let count = 0;
                for (let a = i; a < i + kh; a++)
                    for (let b = j; b < j + kw; b++) {
                        if (a < 0 || a >= h || b < 0 || b >= w) continue;
                        const v = at(x, (p * h + a) * w + b);
                        if (v > most) most = v;
                        sum += v;
                        count++;
                    }
                r.push(<f16>(largest ? most : sum / count));
            }
    return r;
}

function poolings() {
    // windows that do not reach the input's end, and pads on one side
    const x = made(98, 7919, 1013, -0.5);
    let want = pooled(x, 2, 7, 7, 2, 2, 2, 2, 1, 0, false);
    let y = zeros(want.length);
    npuRun(y, x => npuAvgPool(x, { kernel: 2, strides: 2, pads: [1, 0] }), [x, 1, 2, 7, 7]);
    check("average, pads of the height", y, want);
    want = pooled(x, 2, 7, 7, 2, 2, 2, 2, 0, 1, false);
    y = zeros(want.length);
    npuRun(y, x => npuAvgPool(x, { kernel: 2, strides: 2, pads: [0, 1] }), [x, 1, 2, 7, 7]);
    check("average, pads of the width", y, want);
    want = pooled(x, 2, 7, 7, 4, 4, 2, 2, 1, 1, false);
    y = zeros(want.length);
    npuRun(y, x => npuAvgPool(x, { kernel: 4, strides: 2, pads: 1 }), [x, 1, 2, 7, 7]);
    check("average, pads all round", y, want);

    const l = made(32, 7919, 1013, -0.5);
    want = pooled(l, 8, 1, 4, 1, 3, 1, 2, 0, 0, true);
    y = zeros(want.length);
    npuRun(y, x => npuMaxPool1d(x, { kernel: 3, strides: 2 }), [l, 2, 4, 4]);
    check("maximum of one window", y, want);
    // all below 0: a pad is not a 0
    const n = made(56, 7919, 1013, -1.25);
    want = pooled(n, 8, 1, 7, 1, 3, 1, 3, 0, 1, true);
    y = zeros(want.length);
    npuRun(y, x => npuMaxPool1d(x, { kernel: 3, strides: 3, pads: 1 }), [n, 2, 4, 7]);
    check("maximum of numbers below 0, padded", y, want);

    // an array padded with 0s, which are then numbers like the others
    const m = made(60, 7919, 1013, -1.25), wide = zeros(84);
    for (let i = 0; i < 12; i++)
        for (let j = 0; j < 5; j++) wide[i * 7 + j + 1] = m[i * 5 + j];
    want = pooled(wide, 2, 6, 7, 2, 2, 1, 1, 0, 0, true);
    y = zeros(want.length);
    npuRun(y, x => npuMaxPool(npuPad(x, [[0, 0], [0, 0], [0, 0], [1, 1]]), { kernel: 2, strides: 1 }), [m, 1, 2, 6, 5]);
    check("maximum of an array padded with 0s", y, want);
}

function mirrored(i: int, n: int): int {
    return i < 0 ? -i - 1 : i < n ? i : 2 * n - 1 - i;
}

function padsAndSizes() {
    const x = made(12, 7919, 1013, -0.5), y = zeros(30), want = zeros(30);
    for (let i = 0; i < 5; i++)
        for (let j = 0; j < 6; j++) want[i * 6 + j] = x[mirrored(i - 1, 3) * 4 + mirrored(j - 1, 4)];
    npuRun(y, x => npuPad(x, 1, { mode: "symmetric" }), [x, 3, 4]);
    check("a symmetric pad", y, want);

    // heights alone, between the centres of their rows and from corner to corner
    const z = made(18, 7919, 1013, -0.5), r = zeros(36), wantR = zeros(36);
    for (let form = 0; form < 2; form++) {
        for (let p = 0; p < 2; p++)
            for (let i = 0; i < 6; i++) {
                let from = form == 0 ? (i + 0.5) * 3 / 6.0 - 0.5 : i * 2 / 5.0;
                if (from < 0) from = 0;
                if (from > 2) from = 2;
                const low = Math.floor(from) as int;
                const high = low < 2 ? low + 1 : 2;
                for (let j = 0; j < 3; j++)
                    wantR[(p * 6 + i) * 3 + j] = <f16>(at(z, (p * 3 + low) * 3 + j) * (1 - (from - low)) +
                        at(z, (p * 3 + high) * 3 + j) * (from - low));
            }
        if (form == 0) npuRun(r, x => npuResize(x, [6, 3], { mode: "linear" }), [z, 2, 3, 3]);
        else npuRun(r, x => npuResize(x, [6, 3], { mode: "linear", alignCorners: true }), [z, 2, 3, 3]);
        check("a height resized", r, wantR);
    }
}

// x [n, 2, 5, 4, 6], w [3, 2, 1, 2, 3], strides 2
function convolution(n: int) {
    const x = made(n * 240, 7919, 1013, -0.5), w = made(36, 104729, 997, -0.5);
    const y = zeros(n * 36), want = zeros(n * 36);
    for (let b = 0; b < n; b++)
        for (let o = 0; o < 3; o++)
            for (let d = 0; d < 3; d++)
                for (let i = 0; i < 2; i++)
                    for (let j = 0; j < 2; j++) {
                        let sum = 0.0;
                        for (let c = 0; c < 2; c++)
                            for (let a = 0; a < 2; a++)
                                for (let e = 0; e < 3; e++)
                                    sum += at(x, (((b * 2 + c) * 5 + d * 2) * 4 + i * 2 + a) * 6 + j * 2 + e) *
                                        at(w, ((o * 2 + c) * 2 + a) * 3 + e);
                        want[(((b * 3 + o) * 3 + d) * 2 + i) * 2 + j] = <f16>sum;
                    }
    npuRun(y, (x, w) => npuConv3d(x, w, { strides: 2 }), [x, n, 2, 5, 4, 6], [w, 3, 2, 1, 2, 3]);
    check("a convolution with a stride along the depth", y, want);
}

function products() {
    // [4, 2, 2, 8] by [1, 2, 8, 3]: one batch size of two stretched
    const a = made(128, 7919, 1013, -0.5), b = made(48, 104729, 997, -0.5), y = zeros(48), want = zeros(48);
    for (let n = 0; n < 8; n++)
        for (let i = 0; i < 2; i++)
            for (let j = 0; j < 3; j++) {
                let sum = 0.0;
                for (let k = 0; k < 8; k++) sum += at(a, (n * 2 + i) * 8 + k) * at(b, ((n % 2) * 8 + k) * 3 + j);
                want[(n * 2 + i) * 3 + j] = <f16>sum;
            }
    npuRun(y, (a, b) => npuMatMul(a, b), [a, 4, 2, 2, 8], [b, 1, 2, 8, 3]);
    check("a batch stretched along one size", y, want);

    const s = made(18, 7919, 1013, -0.5), m = made(36, 104729, 997, -0.5), r = zeros(24), wantR = zeros(24);
    for (let n = 0; n < 3; n++)
        for (let i = 0; i < 2; i++)
            for (let j = 0; j < 4; j++) {
                let sum = 0.0;
                for (let k = 0; k < 3; k++) sum += at(s, (n * 2 + i) * 3 + k) * 2 * at(m, (n * 3 + k) * 4 + j);
                wantR[(n * 2 + i) * 4 + j] = <f16>sum;
            }
    npuRun(r, (s, m) => npuMatMul(npuReshape(s * 2, [3, 2, 3]), m), [s, 6, 3], [m, 3, 3, 4]);
    check("a product of a doubled array reshaped", r, wantR);
}

function main() {
    poolings();
    padsAndSizes();
    convolution(1);
    convolution(2);
    products();
    if (bad == 0) print("npu pools: ok");
}
