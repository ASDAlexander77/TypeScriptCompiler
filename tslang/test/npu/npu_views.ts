// npuRun's element-wise operations on inputs reshaped, transposed and sliced first, against the CPU: the NPU's compiler
// took some of them in another order, with no error (#1572), so the runtime does such views as it copies the inputs.
// Needs an NPU: run by hand.

function made(n: int, a: int, m: int): f16[] {
    const r: f16[] = [];
    let s = 0;
    for (let i = 0; i < n; i++) {
        r.push(<f16>(s / (m * 1.0) - 0.5));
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

function main() {
    {
        const b = 2, d = 4, l = 4;
        const x = made(b * d * l, 7919, 1013), k = made(b * d * l, 104729, 997), w = made(b * d, 611953, 991);
        const y = zeros(b * d * l), s = zeros(b * l * l), wantY = zeros(b * d * l), wantS = zeros(b * l * l);

        // each row times its weight, less it, at most it
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) * at(w, i / l as int));
        npuRun(y, (x, w) => npuReshape(x, [2, 4, 4, 1]) * npuReshape(w, [2, 4, 1, 1]), [x, 2, 4, 4], [w, 2, 4, 1]);
        check("rows times weights, 2, 4, 4", y, wantY);
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) - at(w, i / l as int));
        npuRun(y, (x, w) => npuReshape(x, [2, 4, 4, 1]) - npuReshape(w, [2, 4, 1, 1]), [x, 2, 4, 4], [w, 2, 4, 1]);
        check("rows less weights, 2, 4, 4", y, wantY);
        // by a column of k
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) * at(k, (i / l as int) * l + 3));
        npuRun(y, (x, k) => npuReshape(x, [2, 4, 4, 1]) * npuReshape(npuSlice(k, 2, 3, 4), [2, 4, 1, 1]),
            [x, 2, 4, 4], [k, 2, 4, 4]);
        check("rows times a column, 2, 4, 4", y, wantY);

        // x and k [b, l, d] here: the products of their rows, as a product broadcast on both sides and a sum
        for (let n = 0; n < b; n++)
            for (let i = 0; i < l; i++)
                for (let j = 0; j < l; j++) {
                    let v = 0.0;
                    for (let c = 0; c < d; c++) v += at(x, (n * l + i) * d + c) * at(k, (n * l + j) * d + c);
                    wantS[(n * l + i) * l + j] = <f16>v;
                }
        npuRun(s, (x, k) => npuSum(npuReshape(npuTranspose(x, [0, 2, 1]), [2, 4, 4, 1]) *
            npuReshape(npuTranspose(k, [0, 2, 1]), [2, 4, 1, 4]), 1), [x, 2, 4, 4], [k, 2, 4, 4]);
        check("products of rows, 2, 4, 4", s, wantS);
    }
    {
        const b = 32, d = 16, l = 16;
        const x = made(b * d * l, 7919, 1013), k = made(b * d * l, 104729, 997), w = made(b * d, 611953, 991);
        const y = zeros(b * d * l), s = zeros(b * l * l), wantY = zeros(b * d * l), wantS = zeros(b * l * l);

        // each row times its weight, less it, at most it
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) * at(w, i / l as int));
        npuRun(y, (x, w) => npuReshape(x, [32, 16, 16, 1]) * npuReshape(w, [32, 16, 1, 1]), [x, 32, 16, 16],
            [w, 32, 16, 1]);
        check("rows times weights, 32, 16, 16", y, wantY);
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) - at(w, i / l as int));
        npuRun(y, (x, w) => npuReshape(x, [32, 16, 16, 1]) - npuReshape(w, [32, 16, 1, 1]), [x, 32, 16, 16],
            [w, 32, 16, 1]);
        check("rows less weights, 32, 16, 16", y, wantY);
        // by a column of k
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) * at(k, (i / l as int) * l + 3));
        npuRun(y, (x, k) => npuReshape(x, [32, 16, 16, 1]) * npuReshape(npuSlice(k, 2, 3, 4), [32, 16, 1, 1]),
            [x, 32, 16, 16], [k, 32, 16, 16]);
        check("rows times a column, 32, 16, 16", y, wantY);

        // x and k [b, l, d] here: the products of their rows, as a product broadcast on both sides and a sum
        for (let n = 0; n < b; n++)
            for (let i = 0; i < l; i++)
                for (let j = 0; j < l; j++) {
                    let v = 0.0;
                    for (let c = 0; c < d; c++) v += at(x, (n * l + i) * d + c) * at(k, (n * l + j) * d + c);
                    wantS[(n * l + i) * l + j] = <f16>v;
                }
        npuRun(s, (x, k) => npuSum(npuReshape(npuTranspose(x, [0, 2, 1]), [32, 16, 16, 1]) *
            npuReshape(npuTranspose(k, [0, 2, 1]), [32, 16, 1, 16]), 1), [x, 32, 16, 16],
            [k, 32, 16, 16]);
        check("products of rows, 32, 16, 16", s, wantS);
    }
    {
        const b = 3, d = 5, l = 7;
        const x = made(b * d * l, 7919, 1013), k = made(b * d * l, 104729, 997), w = made(b * d, 611953, 991);
        const y = zeros(b * d * l), s = zeros(b * l * l), wantY = zeros(b * d * l), wantS = zeros(b * l * l);

        // each row times its weight, less it, at most it
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) * at(w, i / l as int));
        npuRun(y, (x, w) => npuReshape(x, [3, 5, 7, 1]) * npuReshape(w, [3, 5, 1, 1]), [x, 3, 5, 7], [w, 3, 5, 1]);
        check("rows times weights, 3, 5, 7", y, wantY);
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) - at(w, i / l as int));
        npuRun(y, (x, w) => npuReshape(x, [3, 5, 7, 1]) - npuReshape(w, [3, 5, 1, 1]), [x, 3, 5, 7], [w, 3, 5, 1]);
        check("rows less weights, 3, 5, 7", y, wantY);
        // by a column of k
        for (let i = 0; i < b * d * l; i++) wantY[i] = <f16>(at(x, i) * at(k, (i / l as int) * l + 3));
        npuRun(y, (x, k) => npuReshape(x, [3, 5, 7, 1]) * npuReshape(npuSlice(k, 2, 3, 4), [3, 5, 1, 1]),
            [x, 3, 5, 7], [k, 3, 5, 7]);
        check("rows times a column, 3, 5, 7", y, wantY);

        // x and k [b, l, d] here: the products of their rows, as a product broadcast on both sides and a sum
        for (let n = 0; n < b; n++)
            for (let i = 0; i < l; i++)
                for (let j = 0; j < l; j++) {
                    let v = 0.0;
                    for (let c = 0; c < d; c++) v += at(x, (n * l + i) * d + c) * at(k, (n * l + j) * d + c);
                    wantS[(n * l + i) * l + j] = <f16>v;
                }
        npuRun(s, (x, k) => npuSum(npuReshape(npuTranspose(x, [0, 2, 1]), [3, 5, 7, 1]) *
            npuReshape(npuTranspose(k, [0, 2, 1]), [3, 5, 1, 7]), 1), [x, 3, 7, 5], [k, 3, 7, 5]);
        check("products of rows, 3, 5, 7", s, wantS);
    }

    // the same shapes, one of them transposed: nothing broadcast
    const p = made(80, 7919, 1013), q = made(80, 104729, 997), m = zeros(80), wantM = zeros(80);
    for (let i = 0; i < 16; i++)
        for (let j = 0; j < 5; j++) wantM[i * 5 + j] = <f16>Math.max(at(p, i * 5 + j), at(q, j * 16 + i));
    npuRun(m, (p, q) => Math.max(p, npuTranspose(npuReshape(q, [1, 5, 1, 16]), [3, 2, 1, 0])),
        [p, 16, 1, 5, 1], [q, 1, 5, 16]);
    check("the larger of two, one transposed", m, wantM);

    // a batch run in parts (npu_batches.ts), its inputs transposed and cut first: each part takes its own elements
    const n = 1100;
    const g = made(n * 48, 7919, 1013), h = made(n * 48, 104729, 997), e = made(n * 6, 611953, 991);
    const c = zeros(n * 36), wantC = zeros(n * 36);
    for (let z = 0; z < n; z++)
        for (let i = 0; i < 6; i++)
            for (let j = 0; j < 6; j++) {
                let v = 0.0;
                for (let f = 0; f < 8; f++) v += at(g, (z * 6 + i) * 8 + f) * at(h, (z * 6 + j) * 8 + f);
                wantC[(z * 6 + i) * 6 + j] = <f16>(v + at(g, (z * 6 + j) * 8 + i + 1) * at(e, z * 6 + i));
            }
    npuRun(c, (g, h, e) => npuMatMul(g, h, { transposeB: true }) +
        npuTranspose(npuSlice(g, 2, 1, 7), [0, 2, 1]) * npuReshape(e, [-1, 6, 1]), [g, n, 6, 8], [h, n, 6, 8],
            [e, n, 6]);
    check("a batch in parts, its inputs' views", c, wantC);

    // views of what the graph computes: cut into stages
    const u = made(32, 7919, 1013), v = made(8, 104729, 997), o = zeros(32), wantO = zeros(32);
    for (let i = 0; i < 32; i++)
        wantO[i] = <f16>(at(u, i) * at(u, i) * at(v, i / 4 as int) * at(v, i / 4 as int));
    npuRun(o, (u, v) => npuReshape(u * u, [2, 4, 4, 1]) * npuReshape(v * v, [2, 4, 1, 1]), [u, 2, 4, 4], [v, 2, 4, 1]);
    check("rows times weights, both computed", o, wantO);

    // by an operation of one array first, then the view
    for (let i = 0; i < 32; i++) wantO[i] = <f16>(Math.max(at(u, i), 0) * at(v, i / 4 as int) * 2);
    npuRun(o, (u, v) => npuReshape(Math.max(u, 0), [2, 4, 4, 1]) * npuReshape(v * 2, [2, 4, 1, 1]),
        [u, 2, 4, 4], [v, 2, 4, 1]);
    check("rows above 0 times weights", o, wantO);
    // no view: a last size of 1
    const t = made(24, 7919, 1013), b = made(8, 104729, 997), r = zeros(24), wantR = zeros(24);
    for (let i = 0; i < 24; i++) wantR[i] = <f16>(Math.max(at(t, i), 0) * at(b, i / 3 as int));
    npuRun(r, (t, b) => Math.max(t, 0) * b, [t, 4, 2, 3, 1], [b, 4, 2, 1, 1]);
    check("above 0 times weights, the last size 1", r, wantR);

    // a relu of a sum stretched along the rows, which the compiler left out (#1592)
    const q16 = made(256, 7919, 1013), r16 = made(16, 104729, 997), s16 = zeros(256), want16 = zeros(256);
    for (let i = 0; i < 256; i++) want16[i] = <f16>Math.max(at(q16, i) + at(r16, i / 16 as int), 0);
    npuRun(s16, (q, r) => Math.max(q + r, 0), [q16, 16, 16], [r16, 16, 1]);
    check("a sum above 0", s16, want16);
    npuRun(s16, (q, r) => npuRelu(q + r), [q16, 16, 16], [r16, 16, 1]);
    check("npuRelu of a sum", s16, want16);

    if (bad == 0) print("npu views: ok");
}
