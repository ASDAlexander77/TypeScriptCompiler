// Callbacks on the GPU (docs/gpu.md): gpuMap and gpuFilter of a million numbers, gpuFold of sums, of bounding
// boxes and of an order-sensitive combine (affine maps composed), the same each run, gpuSort with a compare, of
// keys and values (stable), of objects by a field, and @kernel functions given callbacks (an arrow with a captured
// variable, a function of the program's), in gpuLaunch and gpuReduce. Checked against the same work on the CPU.
// Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on
// these). It prints:
//
//   callbacks: ok
//
//   tslang --emit=exe gpu_callbacks.ts -o gpu_callbacks.exe     (or tslang --emit=jit gpu_callbacks.ts)

type Box = { x0: number; y0: number; x1: number; y1: number };
type Affine = { a: number; b: number };

class Body {
    constructor(public x: number, public id: int) {}
}

function square(x: number): number {
    return x * x;
}

@kernel
function apply(i: int, a: number[], out: number[], f: (x: number) => number) {
    out[i] = f(a[i]);
}

@kernel
function weigh(i: int, a: number[], w: (x: number, i: int) => number): number {
    return w(a[i], i);
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 1000000;
    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i < n; i++) {
        xs.push(((i * 7919) % 100003) - 50000);
        ys.push((i * 31) % 997);
    }

    // gpuMap: an arrow with a captured variable, with the index, a function of the program's, to booleans, to objects
    const scale = 0.5;
    const scaled = gpuMap(xs, (x) => x * scale);
    const shifted = gpuMap(xs, (x: number, i: int) => x + i);
    const squares = gpuMap(xs, square);
    const negative = gpuMap(xs, (x) => x < 0);
    const points = gpuMap(xs, (x: number, i: int) => ({ x: x, y: ys[i] }));
    let bad = 0;
    for (let i = 0; i < n; i++) {
        if (scaled[i] != xs[i] * scale || shifted[i] != xs[i] + i || squares[i] != xs[i] * xs[i] ||
            negative[i] != xs[i] < 0 || points[i].x != xs[i] || points[i].y != ys[i])
            bad++;
    }
    check("gpuMap " + bad + " " + scaled.length + " " + points.length, bad == 0 && scaled.length == n && points.length == n);
    check("gpuMap of none", gpuMap([] as number[], (x) => x + 1).length == 0);

    // gpuFilter: in order
    const limit = 40000;
    const kept = gpuFilter(xs, (x) => x > limit);
    const expected: number[] = [];
    for (let i = 0; i < n; i++) if (xs[i] > limit) expected.push(xs[i]);
    bad = kept.length == expected.length ? 0 : 1;
    for (let i = 0; i < expected.length && bad == 0; i++) if (kept[i] != expected[i]) bad++;
    check("gpuFilter " + kept.length + " " + expected.length, bad == 0);
    check("gpuFilter of none kept", gpuFilter(xs, (x) => x > 1e9).length == 0);
    const evenPlaces = gpuFilter(ys, (y: number, i: int) => i % 2 == 0);
    check("gpuFilter by index " + evenPlaces.length, evenPlaces.length == n / 2 && evenPlaces[1] == ys[2]);

    // gpuFold: a sum of integers (exact), bounding boxes, affine maps composed in order (not commutative), twice
    const sum = gpuFold((i: int) => xs[i], n, (p: number, q: number) => p + q);
    let cpuSum: number = 0;
    for (let i = 0; i < n; i++) cpuSum += xs[i];
    check("gpuFold sum " + sum + " " + cpuSum, sum == cpuSum);

    const boxOf = (i: int): Box => ({ x0: xs[i], y0: ys[i], x1: xs[i], y1: ys[i] });
    const box = gpuFold(
        (i: int): Box => ({ x0: xs[i], y0: ys[i], x1: xs[i], y1: ys[i] }),
        n,
        (p: Box, q: Box): Box => ({ x0: Math.min(p.x0, q.x0), y0: Math.min(p.y0, q.y0), x1: Math.max(p.x1, q.x1), y1: Math.max(p.y1, q.y1) }));
    let cpuBox = boxOf(0);
    for (let i = 1; i < n; i++) {
        const b = boxOf(i);
        cpuBox = { x0: Math.min(cpuBox.x0, b.x0), y0: Math.min(cpuBox.y0, b.y0), x1: Math.max(cpuBox.x1, b.x1), y1: Math.max(cpuBox.y1, b.y1) };
    }
    check("gpuFold box " + box.x0 + " " + box.y1, box.x0 == cpuBox.x0 && box.y0 == cpuBox.y0 && box.x1 == cpuBox.x1 && box.y1 == cpuBox.y1);

    // x -> a x + b, each index's map applied after those before it: a of 1 or -1, b small, exact in numbers
    const m = 300001;
    const affineOf = (i: int): Affine => ({ a: i % 3 == 0 ? -1 : 1, b: (i % 7) - 3 });
    const composed = gpuFold(
        (i: int): Affine => ({ a: i % 3 == 0 ? -1 : 1, b: (i % 7) - 3 }),
        m,
        (f: Affine, g: Affine): Affine => ({ a: g.a * f.a, b: g.a * f.b + g.b }));
    let cpuComposed = affineOf(0);
    for (let i = 1; i < m; i++) {
        const g = affineOf(i);
        cpuComposed = { a: g.a * cpuComposed.a, b: g.a * cpuComposed.b + g.b };
    }
    check("gpuFold in order " + composed.a + " " + composed.b + " " + cpuComposed.a + " " + cpuComposed.b,
          composed.a == cpuComposed.a && composed.b == cpuComposed.b);

    const fractions = gpuFold((i: int) => 1 / (i + 1), n, (p: number, q: number) => p + q);
    const again = gpuFold((i: int) => 1 / (i + 1), n, (p: number, q: number) => p + q);
    check("gpuFold the same each run " + fractions + " " + again, fractions == again && Math.abs(fractions - 14.392726722865) < 1e-9);

    let threw = false;
    try {
        gpuFold((i: int) => xs[i], 0, (p: number, q: number) => p + q);
    } catch (e) {
        threw = true;
    }
    check("gpuFold of none throws", threw);

    // gpuSort with a compare: descending
    const descending = xs.slice();
    gpuSort(descending, (x, y) => y - x);
    bad = 0;
    for (let i = 1; i < n; i++) if (descending[i - 1] < descending[i]) bad++;
    check("gpuSort descending " + bad, bad == 0 && descending.length == n);

    // keys and values: stable (equal keys keep their values' order)
    const keys: int[] = [];
    const places: int[] = [];
    for (let i = 0; i < n; i++) {
        keys.push((i * 13) % 1000);
        places.push(i);
    }
    gpuSort(keys, places);
    bad = 0;
    for (let i = 1; i < n; i++) {
        if (keys[i - 1] > keys[i] || (keys[i - 1] == keys[i] && places[i - 1] > places[i])) bad++;
        if (keys[i] != (places[i] * 13) % 1000) bad++;
    }
    check("gpuSort keys and values " + bad, bad == 0);

    const prices: number[] = [3.5, -0, 0, NaN, -2, 3.5];
    const labels: string[] = ["a", "b", "c", "d", "e", "f"];
    gpuSort(prices, labels);
    check("gpuSort keys' order " + labels.join(""), labels.join("") == "ebcafd");

    // objects by a field
    const bodies: Body[] = [];
    for (let i = 0; i < 100000; i++) bodies.push(new Body((i * 7919) % 1009, i));
    gpuSort(bodies, (p, q) => p.x - q.x);
    bad = 0;
    for (let i = 1; i < bodies.length; i++) {
        if (bodies[i - 1].x > bodies[i].x || (bodies[i - 1].x == bodies[i].x && bodies[i - 1].id > bodies[i].id)) bad++;
    }
    check("gpuSort objects " + bad, bad == 0);

    // @kernel functions given callbacks
    const out: number[] = [];
    for (let i = 0; i < n; i++) out.push(0);
    const k = 100;
    gpuLaunch(apply, n, xs, out, (x) => x + k);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != xs[i] + k) bad++;
    check("kernel with an arrow " + bad, bad == 0);
    gpuLaunch(apply, n, xs, out, square);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != xs[i] * xs[i]) bad++;
    check("kernel with a function " + bad, bad == 0);
    const weighed = gpuReduce(weigh, 1000, xs, (x: number, i: int) => x * (i % 2));
    let cpuWeighed: number = 0;
    for (let i = 0; i < 1000; i++) cpuWeighed += xs[i] * (i % 2);
    check("gpuReduce with a callback " + weighed + " " + cpuWeighed, weighed == cpuWeighed);

    print(wrong == 0 ? "callbacks: ok" : "callbacks: wrong " + wrong);
}
