// npuRun (docs/npu.md): arrows of npuMatMul and element-wise operations, each one NPU graph, compared with the same
// computation on the CPU from the same f16 inputs. The NPU computes in f16: the check allows 1% of the largest |value|
// plus 0.004. Needs an NPU: run by hand (test/npu/CMakeLists.txt compiles it only).
function halvesOf(n: int, seed: int): f16[] {
    const result: f16[] = [];
    for (let i = 0; i < n; i++) {
        const v: number = ((i * 7 + seed) % 13) / 13.0 - 0.5;
        result.push(v as f16);
    }
    return result;
}

function numbersOf(a: f16[]): number[] {
    const result: number[] = [];
    for (let i = 0; i < a.length; i++) {
        const v: number = a[i];
        result.push(v);
    }
    return result;
}

// x·w on the CPU (x m x k, w k x n)
function product(x: number[], w: number[], m: int, k: int, n: int): number[] {
    const c: number[] = [];
    for (let i = 0; i < m; i++)
        for (let j = 0; j < n; j++) {
            let sum = 0.0;
            for (let p = 0; p < k; p++) sum += x[i * k + p] * w[p * n + j];
            c.push(sum);
        }
    return c;
}

let failed = 0;

function compare(name: string, got: f16[], expected: number[]) {
    let largest = 0.0;
    for (let i = 0; i < expected.length; i++) if (Math.abs(expected[i]) > largest) largest = Math.abs(expected[i]);
    let worst = 0.0;
    for (let i = 0; i < expected.length; i++) {
        const v: number = got[i];
        const error = Math.abs(v - expected[i]);
        if (error > worst) worst = error;
    }

    const allowed = largest * 0.01 + 0.004;
    const ok = worst <= allowed;
    print(name, ok ? "ok" : "WRONG", worst, allowed);
    if (!ok) failed++;
}

function main() {
    const m = 32, k = 64, n = 48;
    const x = halvesOf(m * k, 1);
    const w = halvesOf(k * n, 5);
    const b = halvesOf(n, 3);
    const xs = numbersOf(x), ws = numbersOf(w), bs = numbersOf(b);
    const xw = product(xs, ws, m, k, n);

    // a layer: relu(x·w + b), b broadcast over the rows
    const layer = halvesOf(m * n, 0);
    npuRun(layer, (x, w, b) => Math.max(npuMatMul(x, w) + b, 0), [x, m, k], [w, k, n], [b, n]);
    const layerExpected: number[] = [];
    for (let i = 0; i < m * n; i++) layerExpected.push(Math.max(xw[i] + bs[i % n], 0));
    compare("relu(x.w + b)", layer, layerExpected);

    // the same with npuRelu, and a block body
    const layer2 = halvesOf(m * n, 0);
    npuRun(layer2, (x, w, b) => { return npuRelu(npuMatMul(x, w) + b); }, [x, m, k], [w, k, n], [b, n]);
    compare("npuRelu", layer2, layerExpected);

    // softmax of each row of x·w (times 4, to spread the values)
    const soft = halvesOf(m * n, 0);
    npuRun(soft, (x, w) => npuSoftmax(npuMatMul(x, w) * 4), [x, m, k], [w, k, n]);
    const softExpected: number[] = [];
    for (let i = 0; i < m; i++) {
        let sum = 0.0;
        for (let j = 0; j < n; j++) sum += Math.exp(xw[i * n + j] * 4);
        for (let j = 0; j < n; j++) softExpected.push(Math.exp(xw[i * n + j] * 4) / sum);
    }
    compare("softmax(x.w * 4)", soft, softExpected);

    // element-wise only, 1-D: sigmoid(2a - b) + |a|, sqrt(a² + b²), tanh, a clamp, exp/log, ** and division
    const count = 1000;
    const a1 = halvesOf(count, 2), b1 = halvesOf(count, 9);
    const as = numbersOf(a1), bs1 = numbersOf(b1);
    const out = halvesOf(count, 0);
    const expected: number[] = [];

    npuRun(out, (a, b) => npuSigmoid(a * 2 - b) + Math.abs(a), [a1, count], [b1, count]);
    for (let i = 0; i < count; i++) expected.push(1 / (1 + Math.exp(-(as[i] * 2 - bs1[i]))) + Math.abs(as[i]));
    compare("sigmoid(2a - b) + |a|", out, expected);

    npuRun(out, (a, b) => Math.sqrt(a * a + b ** 2), [a1, count], [b1, count]);
    for (let i = 0; i < count; i++) expected[i] = Math.sqrt(as[i] * as[i] + bs1[i] * bs1[i]);
    compare("sqrt(a*a + b**2)", out, expected);

    npuRun(out, (a) => Math.min(Math.max(Math.tanh(a * 3) * 1.5, -1), 1), [a1, count]);
    for (let i = 0; i < count; i++) expected[i] = Math.min(Math.max(Math.tanh(as[i] * 3) * 1.5, -1), 1);
    compare("clamp(tanh(3a) * 1.5)", out, expected);

    npuRun(out, (a, b) => Math.log(Math.exp(a) + 1) / (b * b + 1) - -a, [a1, count], [b1, count]);
    for (let i = 0; i < count; i++) expected[i] = Math.log(Math.exp(as[i]) + 1) / (bs1[i] * bs1[i] + 1) + as[i];
    compare("log(exp(a) + 1) / (b*b + 1) + a", out, expected);

    // a 2-D input with a 1-D one broadcast down its columns' length: (r x c) * (c)
    const grid = halvesOf(6 * 5, 4), row = halvesOf(5, 7);
    const gs = numbersOf(grid), rs = numbersOf(row);
    const scaled = halvesOf(6 * 5, 0);
    npuRun(scaled, (g, r) => g * r - 0.25, [grid, 6, 5], [row, 5]);
    const scaledExpected: number[] = [];
    for (let i = 0; i < 30; i++) scaledExpected.push(gs[i] * rs[i % 5] - 0.25);
    compare("g * r - 0.25", scaled, scaledExpected);

    // an input as it is, through the graph
    const copy = halvesOf(count, 0);
    npuRun(copy, (a) => a, [a1, count]);
    compare("a", copy, as);

    // several results from one graph: each row's sum and max (two shapes: 6 and 6 x 1)
    const sums = halvesOf(6, 0), tops = halvesOf(6, 0);
    npuRun([sums, tops], (g) => [npuSum(g), npuReduceMax(g, -1, true)], [grid, 6, 5]);
    const sumsExpected: number[] = [], topsExpected: number[] = [];
    for (let i = 0; i < 6; i++) {
        let sum = 0.0, top = -1e9;
        for (let j = 0; j < 5; j++) {
            sum += gs[i * 5 + j];
            top = Math.max(top, gs[i * 5 + j]);
        }
        sumsExpected.push(sum);
        topsExpected.push(top);
    }
    compare("[sum, max] of rows: sum", sums, sumsExpected);
    compare("[sum, max] of rows: max", tops, topsExpected);

    // a layer and the softmax of the same product, and the input itself; then the same value twice
    const layer3 = halvesOf(m * n, 0), soft2 = halvesOf(m * n, 0), through = halvesOf(n, 0);
    npuRun([layer3, soft2, through], (x, w, b) => [npuRelu(npuMatMul(x, w) + b), npuSoftmax(npuMatMul(x, w) * 4), b],
           [x, m, k], [w, k, n], [b, n]);
    compare("[layer, softmax, b]: layer", layer3, layerExpected);
    compare("[layer, softmax, b]: softmax", soft2, softExpected);
    compare("[layer, softmax, b]: b", through, bs);
    const twice1 = halvesOf(count, 0), twice2 = halvesOf(count, 0);
    npuRun([twice1, twice2], (a) => [Math.abs(a), Math.abs(a)], [a1, count]);
    const absolute: number[] = [];
    for (let i = 0; i < count; i++) absolute.push(Math.abs(as[i]));
    compare("[|a|, |a|]: first", twice1, absolute);
    compare("[|a|, |a|]: second", twice2, absolute);

    // Float16Arrays: inputs, a result, a result written into a subarray (its own window of a bigger array), and a
    // product of npuMatMul
    const x16 = new Float16Array(m * k), w16 = new Float16Array(k * n), b16 = new Float16Array(n);
    for (let i = 0; i < m * k; i++) x16[i] = xs[i];
    for (let i = 0; i < k * n; i++) w16[i] = ws[i];
    for (let i = 0; i < n; i++) b16[i] = bs[i];
    const layer16 = new Float16Array(m * n);
    npuRun(layer16, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x16, m, k], [w16, k, n], [b16, n]);
    const layer16s: f16[] = [];
    for (let i = 0; i < m * n; i++) layer16s.push(layer16[i]);
    compare("Float16Array layer", layer16s, layerExpected);

    const wide = new Float16Array(m * n + 10);
    for (let i = 0; i < wide.length; i++) wide[i] = -7;
    npuRun(wide.subarray(5, 5 + m * n), (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x16, m, k], [w16, k, n], [b, n]);
    const window: f16[] = [];
    for (let i = 0; i < m * n; i++) window.push(wide[5 + i]);
    compare("Float16Array subarray result", window, layerExpected);
    let untouched = true;
    for (let i = 0; i < 5; i++) untouched = untouched && wide[i] == -7 && wide[5 + m * n + i] == -7;
    print("Float16Array subarray: elements around it", untouched ? "ok" : "WRONG");
    if (!untouched) failed++;

    const product16 = new Float16Array(m * n);
    npuMatMul(product16, x16, w16, m, n, k);
    const product16s: f16[] = [];
    for (let i = 0; i < m * n; i++) product16s.push(product16[i]);
    compare("npuMatMul of Float16Arrays", product16s, xw);

    print(failed == 0 ? "all ok" : "FAILED");
    if (failed != 0) throw "npuRun failed";
}
