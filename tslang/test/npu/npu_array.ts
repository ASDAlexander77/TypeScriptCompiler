// NpuArray (docs/npu.md): arrays in memory the NPU reads itself, made by npuArray() and given to npuRun, npuMatMul and
// npuLaunch where they take an f16[]. Every call gives the same bits as the same call with f16[]s: plain, in groups,
// in stages, in parts of a batch, with folded views, windows and gathers; arrays longer than their sizes, one array
// given twice, a result written over an input; an array freed and another made in its place; more arrays than a graph
// keeps recordings for; parts of one written (npuWrite's at, from and count). Needs an NPU and its driver, so it is not
// part of the test suite (test/npu/CMakeLists.txt compiles programs with these).
//
//   tslang --emit=exe npu_array.ts -o npu_array.exe     (with -mm=rc and -mm=own too)

let seed = 1;
function random(): number {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647 * 4 - 2;
}

function values(n: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) a.push(<f16>random());
    return a;
}

function zeros(n: int): f16[] {
    const a: f16[] = [];
    for (let i = 0; i < n; i++) a.push(<f16>0);
    return a;
}

let failed = 0;
function same(what: string, got: f16[], wanted: f16[]) {
    let wrong = 0;
    if (got.length != wanted.length) wrong = -1;
    else for (let i = 0; i < got.length; i++) if (!(got[i] == wanted[i])) wrong++;
    if (wrong != 0) {
        failed++;
        print("WRONG", what, wrong, "of", wanted.length);
    }
}

@kernel
function mix(i: int, x: f16[], y: f16[], out: f16[], by: number) {
    out[i] = x[i] * by + y[i];
}

@kernel
function blur(i: int, x: f16[], out: f16[]) {
    out[i] = x[i] + x[i + 1] + x[i + 2];
}

@kernel
function pick(i: int, x: f16[], idx: int[], out: f16[]) {
    out[i] = x[idx[i]];
}

class Layer {
    constructor(public weights: NpuArray, public bias: NpuArray) {}

    run(out: f16[], x: f16[], m: int, k: int, n: int) {
        npuRun(out, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x, m, k], [this.weights, k, n], [this.bias, n]);
    }
}

function plain() {
    const m = 24, k = 32, n = 40;
    const x = values(m * k), w = values(k * n), b = values(n);
    const wanted = zeros(m * n), got = zeros(m * n);
    const layer = new Layer(npuArray(w), npuArray(b));
    // f16[], NpuArray, f16[] again: one graph
    npuRun(wanted, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x, m, k], [w, k, n], [b, n]);
    layer.run(got, x, m, k, n);
    same("plain", got, wanted);
    const again = zeros(m * n);
    npuRun(again, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x, m, k], [w, k, n], [b, n]);
    same("f16[] after", again, wanted);

    // everything on the NPU, the result in a longer array whose end stays
    const xd = npuArray(x), out = npuArray(m * n + 7);
    const longer = values(m * n + 7);
    npuWrite(out, longer);
    npuRun(out, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [xd, m, k], [layer.weights, k, n], [layer.bias, n]);
    const all = npuRead(out);
    for (let i = 0; i < m * n; i++) longer[i] = wanted[i];
    same("into an NpuArray", all, longer);

    // new numbers in the same array
    const x2 = values(m * k);
    npuWrite(xd, x2);
    npuRun(wanted, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x2, m, k], [w, k, n], [b, n]);
    layer.run(got, x2, m, k, n);
    same("other x", got, wanted);
    npuRun(got, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [xd, m, k], [layer.weights, k, n], [layer.bias, n]);
    same("npuWrite", got, wanted);

    // npuMatMul
    npuMatMul(wanted, x2, w, m, n, k);
    npuMatMul(got, xd, layer.weights, m, n, k);
    same("npuMatMul", got, wanted);

    // one array twice, over itself, and only its first elements
    const twice = npuArray(x), host = x.slice();
    npuRun(twice, (a, b) => a * b + a, [twice, m * k], [twice, m * k]);
    npuRun(host, (a, b) => a * b + a, [host, m * k], [host, m * k]);
    same("over itself", npuRead(twice), host);
    npuRun(twice, (a) => Math.tanh(a), [twice, 100]);
    npuRun(host, (a) => Math.tanh(a), [host, 100]);
    same("its first elements", npuRead(twice), host);
    npuFree(twice);
    assert(xd.length == m * k && npuArray(0).length == 0);
}

function groups() {
    const n = 300;
    const x = values(n), y = values(n);
    const a = zeros(n), b = zeros(n), c = zeros(n);
    const xd = npuArray(x), yd = npuArray(y), ad = npuArray(n), bd = npuArray(n), cd = npuArray(n);
    npuRun(a, (x, y) => x * y, [x, n], [y, n]);
    npuRun(b, (a, x) => Math.tanh(a) + x, [a, n], [x, n]);
    npuRun(c, (a, b) => a - b, [a, n], [b, n]);

    npuRun(ad, (x, y) => x * y, [xd, n], [yd, n]);
    npuRun(bd, (a, x) => Math.tanh(a) + x, [ad, n], [xd, n]);
    npuRun(cd, (a, b) => a - b, [ad, n], [bd, n]);
    same("group a", npuRead(ad), a);
    same("group b", npuRead(bd), b);
    same("group c", npuRead(cd), c);

    // freed right after the group that reads it
    const gone = npuArray(x);
    npuRun(ad, (x, y) => x + y, [gone, n], [yd, n]);
    npuRun(bd, (a, x) => a * x, [ad, n], [gone, n]);
    npuFree(gone);
    npuRun(a, (x, y) => x + y, [x, n], [y, n]);
    npuRun(b, (a, x) => a * x, [a, n], [x, n]);
    same("group, then freed", npuRead(bd), b);
}

function launches() {
    const n = 256;
    const x = values(n + 2), y = values(n);
    const idx: int[] = [];
    for (let i = 0; i < n; i++) idx.push((i * 7) % n);
    const wanted = zeros(n), xd = npuArray(x), yd = npuArray(y), out = npuArray(n);
    npuLaunch(mix, n, x, y, wanted, 1.5);
    npuLaunch(mix, n, xd, yd, out, 1.5);
    same("npuLaunch", npuRead(out), wanted);
    npuLaunch(blur, n, x, wanted);
    npuLaunch(blur, n, xd, out);
    same("a window", npuRead(out), wanted);
    npuLaunch(pick, n, x, idx, wanted);
    npuLaunch(pick, n, xd, idx, out);
    same("a gather", npuRead(out), wanted);
}

function shapes() {
    // a folded view of an input, and a Float16Array
    const a = values(12 * 20), b = values(20 * 12);
    const wanted = zeros(240), got = zeros(240);
    npuRun(wanted, (a, b) => npuTranspose(a, [1, 0]) * b, [a, 12, 20], [b, 20, 12]);
    const ad = npuArray(a), bd = npuArray(b);
    npuRun(got, (a, b) => npuTranspose(a, [1, 0]) * b, [ad, 12, 20], [bd, 20, 12]);
    same("a view", got, wanted);

    // in stages: an operation of two arrays, one a view of something computed
    npuRun(wanted, (a, b) => npuTranspose(Math.tanh(a), [1, 0]) * b, [a, 12, 20], [b, 20, 12]);
    npuRun(got, (a, b) => npuTranspose(Math.tanh(a), [1, 0]) * b, [ad, 12, 20], [bd, 20, 12]);
    same("stages", got, wanted);

    const typed = new Float16Array(240);
    for (let i = 0; i < 240; i++) typed[i] = a[i];
    const td = npuArray(typed), back = new Float16Array(240);
    npuRead(td, back);
    for (let i = 0; i < 240; i++) assert(back[i] == typed[i]);

    // a batch run in parts, its second matrix the parts' own
    const batch = 1200, s = 4;
    const p = values(batch * s * s), q = values(batch * s * s), shared = values(s);
    const all = zeros(batch * s * s), parts = zeros(batch * s * s);
    npuRun(all, (p, q, w) => npuMatMul(p, q) + w, [p, batch, s, s], [q, batch, s, s], [shared, s]);
    const pd = npuArray(p), qd = npuArray(q), sd = npuArray(shared);
    npuRun(parts, (p, q, w) => npuMatMul(p, q) + w, [pd, batch, s, s], [qd, batch, s, s], [sd, s]);
    same("a batch in parts", parts, all);
}

// parts of one written, between calls and by groups' results, against the same copies of f16[]s
function written() {
    const n = 200;
    const host = values(n), d = npuArray(host), two = values(n), got = zeros(n), wanted = zeros(n);
    for (let round = 0; round < 30; round++) {
        const source = values(1 + round * 5);
        const from: int = (round * 3) % source.length, at: int = (round * 37) % n;
        let count: int = source.length - from;
        if (count > n - at) count = n - at;
        npuWrite(d, source, at, from, count);
        for (let i = 0; i < count; i++) host[at + i] = source[from + i];
        npuRun(got, (a, b) => a * b, [d, n], [two, n]);
        npuRun(wanted, (a, b) => a * b, [host, n], [two, n]);
        same("a part, round " + round, got, wanted);
    }

    // all of an array, the rest of one, none, and up to the end; a number for a place
    const few = values(10);
    const place: number = 50;
    npuWrite(d, few, place);
    for (let i = 0; i < 10; i++) host[50 + i] = few[i];
    npuWrite(d, few, 100, 4);
    for (let i = 4; i < 10; i++) host[100 + i - 4] = few[i];
    npuWrite(d, few, n, 3, 0);
    npuWrite(d, few, 0, 10);
    npuWrite(d, few, n - 10);
    for (let i = 0; i < 10; i++) host[n - 10 + i] = few[i];
    const typed = new Float16Array(6);
    for (let i = 0; i < 6; i++) typed[i] = few[i];
    npuWrite(d, typed, 20, 1, 4);
    for (let i = 0; i < 4; i++) host[20 + i] = few[1 + i];
    same("parts", npuRead(d), host);

    // from a group's result, into what the group reads: the group is run first
    const g = zeros(n), h = zeros(n), ga = zeros(n), ha = zeros(n);
    for (let round = 0; round < 5; round++) {
        npuRun(g, (a, b) => a + b, [d, n], [two, n]);
        npuRun(h, (g, a) => g * 0.5 - a, [g, n], [d, n]);
        npuWrite(d, h, round * 40, round, 40);
        npuRun(ga, (a, b) => a + b, [host, n], [two, n]);
        npuRun(ha, (g, a) => g * 0.5 - a, [ga, n], [host, n]);
        for (let i = 0; i < 40; i++) host[round * 40 + i] = ha[round + i];
        same("a group's result, round " + round, h, ha);
    }
    same("from groups", npuRead(d), host);
}

// freed, and others made where they were; and forgotten ones
function churn() {
    const wanted = zeros(64), got = zeros(64);
    for (let round = 0; round < 40; round++) {
        const n = 64 + (round % 3) * 4000;
        const x = values(n), w = values(64);
        const xd = npuArray(x), wd = npuArray(w);
        npuRun(wanted, (x, w) => x * w + 1, [x, 64], [w, 64]);
        npuRun(got, (x, w) => x * w + 1, [xd, 64], [wd, 64]);
        same("round " + round, got, wanted);
        if (round % 2 == 0) {
            npuFree(xd);
            npuFree(wd);
        }
    }
}

// more arrays than a graph keeps recordings for (256), twice over
function many() {
    const count = 300, x = values(16);
    const hosts: f16[][] = [];
    const arrays: NpuArray[] = [];
    for (let i = 0; i < count; i++) {
        hosts.push(values(16));
        arrays.push(npuArray(hosts[i]));
    }
    const got = zeros(16);
    for (let round = 0; round < 2; round++)
        for (let i = 0; i < count; i++) {
            npuRun(got, (x, w) => npuMatMul(x, w), [x, 4, 4], [arrays[i], 4, 4]);
            const wanted = zeros(16);
            npuRun(wanted, (x, w) => npuMatMul(x, w), [x, 4, 4], [hosts[i], 4, 4]);
            same("array " + i, got, wanted);
        }
}

// more graphs than are kept (16), and the first again
function graphs() {
    const x = values(400), xd = npuArray(x);
    for (let round = 0; round < 2; round++)
        for (let n = 10; n < 30; n++) {
            const wanted = zeros(n), got = zeros(n);
            npuRun(wanted, (x) => x * x - 1, [x, n]);
            npuRun(got, (x) => x * x - 1, [xd, n]);
            same("graph of " + n, got, wanted);
        }
}

function main() {
    plain();
    groups();
    launches();
    shapes();
    written();
    churn();
    many();
    graphs();
    plain();
    print(failed == 0 ? "all the same" : "FAILED");
    assert(failed == 0);
}
