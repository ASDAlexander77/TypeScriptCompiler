// Chains of gpuMap and gpuFilter written as one expression (docs/gpu.md, "Callbacks"): gpuMap(gpuMap(a, f), g) is
// one kernel, and a chain with a filter is its two, the arrays between not made. Each chain gives what the same
// chain through named arrays gives (each call on its own) and what the CPU computes. Needs a GPU and its driver,
// so it is not part of the test suite (test/gpu/compile/fused.ts compiles the chains). It prints:
//
//   fused: ok
//
//   tslang --emit=exe gpu_fused.ts -o gpu_fused.exe     (or tslang --emit=jit gpu_fused.ts)

type P = { x: number, y: number };

function half(x: number): number {
    return x * 0.5;
}

function same(x: number[], y: number[]): boolean {
    if (x.length != y.length) return false;
    for (let i = 0; i < x.length; i++) if (x[i] != y[i]) return false;
    return true;
}

function main() {
    const n = 1000003;
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push((i * 7919) % 1000 - 500);
    const k = 3;
    let bad = 0;

    // map of a map, a function's name and the index
    const m2 = gpuMap(gpuMap(a, (x) => x * k), (y, i) => y + i);
    const m1 = gpuMap(a, (x) => x * k);
    const m2s = gpuMap(m1, (y, i) => y + i);
    const m2c: number[] = [];
    for (let i = 0; i < n; i++) m2c.push(a[i] * k + i);
    if (!same(m2, m2s) || !same(m2, m2c)) bad++;

    const m3 = gpuMap(gpuMap(gpuMap(a, half), (x) => x + 1), (x, i) => x * 2 - i);
    const m3c: number[] = [];
    for (let i = 0; i < n; i++) m3c.push((half(a[i]) + 1) * 2 - i);
    if (!same(m3, m3c)) bad++;

    // to another type and back: an int in the middle keeps an int's value
    const viaInt = gpuMap(gpuMap(a, (x): int => x / 7), (v) => v * 1.5);
    const viaIntC: number[] = [];
    for (let i = 0; i < n; i++) {
        const v: int = a[i] / 7;
        viaIntC.push(v * 1.5);
    }
    if (!same(viaInt, viaIntC)) bad++;

    // to objects and from them
    const lens = gpuMap(gpuMap(a, (x, i): P => ({ x: x, y: i })), (p) => p.x + p.y * 2);
    const lensC: number[] = [];
    for (let i = 0; i < n; i++) lensC.push(a[i] + i * 2);
    if (!same(lens, lensC)) bad++;

    // a filter of a map: the map runs once for each element, its value kept for the places
    const fm = gpuFilter(gpuMap(a, (x) => x * k), (y) => y > 600);
    const fms = gpuFilter(m1, (y) => y > 600);
    const fmc: number[] = [];
    for (let i = 0; i < n; i++) if (a[i] * k > 600) fmc.push(a[i] * k);
    if (!same(fm, fms) || !same(fm, fmc)) bad++;

    // a map of a filter: its index is the place in the filtered array
    const mf = gpuMap(gpuFilter(a, (x, i) => x < 0 && i % 2 == 0), (x, i) => x * 10 + i);
    const f1 = gpuFilter(a, (x, i) => x < 0 && i % 2 == 0);
    const mfs = gpuMap(f1, (x, i) => x * 10 + i);
    const mfc: number[] = [];
    for (let i = 0; i < n; i++) if (a[i] < 0 && i % 2 == 0) mfc.push(a[i] * 10 + mfc.length);
    if (!same(mf, mfs) || !same(mf, mfc)) bad++;

    // maps before and after a filter
    const both = gpuMap(gpuMap(gpuFilter(gpuMap(a, (x) => x + 1000), (y) => y % 3 == 0), (y) => y / 3), (z, i) => z - i);
    const bothC: number[] = [];
    for (let i = 0; i < n; i++) {
        const y = a[i] + 1000;
        if (y % 3 == 0) bothC.push(y / 3 - bothC.length);
    }
    if (!same(both, bothC)) bad++;

    // two filters: the inner chain fused, the outer filter on its own
    const ff = gpuFilter(gpuFilter(gpuMap(a, (x) => x * 2), (y) => y > 0), (y, i) => i % 3 == 0);
    const ffc: number[] = [];
    let kept = 0;
    for (let i = 0; i < n; i++) {
        const y = a[i] * 2;
        if (y > 0) {
            if (kept % 3 == 0) ffc.push(y);
            kept++;
        }
    }
    if (!same(ff, ffc)) bad++;

    // nothing kept, and an empty array
    const none = gpuMap(gpuFilter(a, (x) => x > 100000), (x) => x + 1);
    if (none.length != 0) bad++;
    const empty: number[] = [];
    const e2 = gpuMap(gpuMap(empty, (x) => x + 1), (x) => x * 2);
    const e3 = gpuMap(gpuFilter(gpuMap(empty, (x) => x + 1), (x) => x > 0), (x) => x * 2);
    if (e2.length != 0 || e3.length != 0) bad++;

    print(bad == 0 ? "fused: ok" : "fused: wrong " + bad);
}
