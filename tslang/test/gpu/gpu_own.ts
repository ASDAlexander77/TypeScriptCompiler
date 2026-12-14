// -mm=own (docs/gpu.md, "Memory models"; docs/superpowers/specs/2026-12-14-gpu-own-design.md stage 1): a launch lends
// its kernel the caller's objects and arrays, the copy back writes their fields of numbers; a GpuArray is its owner's,
// whose drop gives its GPU memory back; the library's builtins give their results to the caller. Run by hand, under
// -mm=gc, -mm=rc and -mm=own (the same output): `tslang --emit=jit -mm=own gpu_own.ts`.
class P {
    x: number;
    y: number;
    constructor(x: number, y: number) { this.x = x; this.y = y; }
}

class Item {
    key: number;
    id: number;
    constructor(key: number, id: number) { this.key = key; this.id = id; }
}

@kernel
function move(i: int, ps: P[], by: number) {
    const tmp: number[] = [ps[i].x, ps[i].y];
    ps[i].x = tmp[0] + by;
    ps[i].y = tmp[1] * by;
}

@kernel
function twice(i: int, xs: float[]) {
    xs[i] = xs[i] * 2;
}

function check(what: string, ok: boolean) {
    print(what + (ok ? " ok" : " WRONG"));
}

function launches(n: int) {
    const ps: P[] = [];
    for (let i = 0; i < n; i++) ps.push(new P(i, i + 1));
    gpuLaunch(move, n, ps, 2);
    let wrong = 0;
    for (let i = 0; i < n; i++) if (ps[i].x != i + 2 || ps[i].y != (i + 1) * 2) wrong++;
    check("launch of objects", wrong == 0);

    const xs: number[] = [];
    for (let i = 0; i < n; i++) xs.push(i);
    const sum = gpuReduce((i: int) => xs[i], n);
    check("gpuReduce " + sum, sum == n * (n - 1) / 2);
}

function arrays(n: int) {
    const host: float[] = [];
    for (let i = 0; i < n; i++) host.push(i);
    for (let round = 0; round < 3; round++) {
        const d = gpuArray(host);
        gpuLaunch(twice, n, d);
        gpuLaunch(twice, n, d);
        const back = gpuRead(d);
        check("GpuArray round " + round, back.length == n && back[5] == 20);
    }
}

function callbacks(n: int) {
    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i < n; i++) { xs.push(i); ys.push(n - i); }
    const sums = gpuMap(xs, (x: number, i: int) => x + ys[i]);
    let wrong = 0;
    for (let i = 0; i < n; i++) if (sums[i] != n) wrong++;
    check("gpuMap", wrong == 0 && sums.length == n);

    const even = gpuFilter(xs, (x: number) => x % 2 == 0);
    check("gpuFilter " + even.length, even.length == n / 2 && even[3] == 6);

    const total = gpuFold((i: int) => xs[i] * ys[i], n, (p: number, q: number) => p + q);
    let cpu: number = 0;
    for (let i = 0; i < n; i++) cpu += xs[i] * ys[i];
    check("gpuFold " + total, total == cpu);

    const items: Item[] = [];
    for (let i = 0; i < 100; i++) items.push(new Item((i * 37) % 100, i));
    gpuSort(items, (a: Item, b: Item) => a.key - b.key);
    wrong = 0;
    for (let i = 0; i < 100; i++) if (items[i].key != i) wrong++;
    check("gpuSort of objects " + items[0].id + " " + items[99].id, wrong == 0);

    const keys: number[] = [];
    for (let i = 0; i < n; i++) keys.push((i * 7) % n);
    gpuSort(keys, (a: number, b: number) => a - b);
    check("gpuSort of numbers", keys[0] == 0 && keys[n - 1] == n - 1);
}

function batches(n: int) {
    // gpuBatch keeps `data` (a const made outside its function) on the GPU between launches; `scratch`, made inside,
    // is copied in and back by each launch under -mm=own (not read inside the batch: under gc the batch still has it)
    const data: float[] = [];
    for (let i = 0; i < n; i++) data.push(i);
    for (let round = 0; round < 3; round++) {
        gpuBatch(() => {
            const scratch: float[] = [];
            for (let i = 0; i < n; i++) scratch.push(1);
            for (let k = 0; k < 4; k++) {
                gpuLaunch(twice, n, data);
                gpuLaunch(twice, n, scratch);
            }
        });
    }
    check("batch data " + data[1], data[1] == 4096 && data[3] == 3 * 4096);
}

function matmul() {
    const m = 3, k = 4, n = 2;
    const a: float[] = [], b: float[] = [], c: float[] = [];
    for (let i = 0; i < m * k; i++) a.push(i);
    for (let i = 0; i < k * n; i++) b.push(1);
    for (let i = 0; i < m * n; i++) c.push(0);
    gpuMatMul(c, a, b, m, n, k);
    check("gpuMatMul " + c[0] + " " + c[5], c[0] == 6 && c[5] == 38);
}

function main() {
    const n: int = 4096;
    launches(n);
    arrays(n);
    callbacks(n);
    batches(n);
    matmul();
    print("done");
}
