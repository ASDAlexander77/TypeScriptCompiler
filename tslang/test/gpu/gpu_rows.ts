// Launches in a row (docs/gpu.md, "Launches in a row"): gpuLaunch calls with nothing between them that reads or
// writes the program's memory keep their arrays on the GPU from the first to the last, and the results are those
// of launching each on its own (TSLANG_GPU_ROWS=0) and of the CPU. Needs a GPU and its driver, so it is not part
// of the test suite (test/gpu/compile/rows.ts compiles the rows). It prints:
//
//   rows: ok
//
//   tslang --emit=exe gpu_rows.ts -o gpu_rows.exe     (or tslang --emit=jit gpu_rows.ts)

@kernel
function step(i: int, a: number[], b: number[]) {
    b[i] = a[i] * 0.5 + 1;
}

@kernel
function scale(i: int, a: number[]) {
    a[i] = a[i] * 2 + i;
}

@kernel
function fill(i: int, a: number[], v: number) {
    a[i] = v + i;
}

class Counter {
    total: number = 0;
}

@kernel
function addTo(i: int, a: number[], c: Counter) {
    if (i == 0) c.total += a[0];
}

function cpuStep(a: number[], b: number[]) {
    for (let i = 0; i < a.length; i++) b[i] = a[i] * 0.5 + 1;
}

function cpuScale(a: number[]) {
    for (let i = 0; i < a.length; i++) a[i] = a[i] * 2 + i;
}

function made(n: int): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push((i % 13) * 0.25);
    return a;
}

function same(x: number[], y: number[]): boolean {
    if (x.length != y.length) return false;
    for (let i = 0; i < x.length; i++) if (x[i] != y[i]) return false;
    return true;
}

function main() {
    const n = 100000;
    let bad = 0;

    // a loop swapping two arrays
    let a = made(n);
    let b = made(n);
    let ca = made(n);
    let cb = made(n);
    for (let r = 0; r < 21; r++) {
        gpuLaunch(step, a.length, a, b);
        const t = a;
        a = b;
        b = t;
    }
    for (let r = 0; r < 21; r++) {
        cpuStep(ca, cb);
        const t = ca;
        ca = cb;
        cb = t;
    }
    if (!same(a, ca) || !same(b, cb)) bad++;

    // one after another, then read
    const x = made(n);
    const y = made(n);
    const cx = made(n);
    const cy = made(n);
    gpuLaunch(step, x.length, x, y);
    gpuLaunch(scale, y.length, y);
    gpuLaunch(step, y.length, y, x);
    cpuStep(cx, cy);
    cpuScale(cy);
    cpuStep(cy, cx);
    if (!same(x, cx) || !same(y, cy)) bad++;

    // a write-only array filled, then used, in a loop
    const z: number[] = [];
    z.length = n;
    for (let r = 0; r < 3; r++) {
        gpuLaunch(fill, n, z, 7);
        gpuLaunch(scale, n, z);
    }
    for (let i = 0; i < n; i++) if (z[i] != (7 + i) * 2 + i) bad++;

    // a class object a loop's launches add to
    const c = new Counter();
    const w = made(n);
    for (let r = 0; r < 4; r++) gpuLaunch(addTo, n, w, c);
    if (c.total != w[0] * 4) bad++;

    // the CPU's change between rows is seen by the next
    const v = made(n);
    const cv = made(n);
    for (let r = 0; r < 2; r++) gpuLaunch(scale, n, v);
    v[3] = 100;
    for (let r = 0; r < 2; r++) gpuLaunch(scale, n, v);
    cpuScale(cv);
    cpuScale(cv);
    cv[3] = 100;
    cpuScale(cv);
    cpuScale(cv);
    if (!same(v, cv)) bad++;

    // an array of a constant length (which may live on the stack), read between launches
    const s = new Array<number>(64);
    const cs = new Array<number>(64);
    for (let r = 0; r < 3; r++) gpuLaunch(scale, 64, s);
    const seen = s[5];
    gpuLaunch(scale, 64, s);
    gpuLaunch(scale, 64, s);
    for (let r = 0; r < 3; r++) cpuScale(cs);
    const cseen = cs[5];
    for (let r = 0; r < 2; r++) cpuScale(cs);
    if (seen != cseen || !same(s, cs)) bad++;

    // in a catch and a finally
    const e1 = made(n);
    const ce = made(n);
    try {
        throw 1;
    } catch (err) {
        gpuLaunch(scale, n, e1);
        gpuLaunch(scale, n, e1);
    } finally {
        gpuLaunch(scale, n, e1);
        gpuLaunch(scale, n, e1);
    }
    for (let r = 0; r < 4; r++) cpuScale(ce);
    if (!same(e1, ce)) bad++;

    // a row inside gpuBatch
    const u = made(n);
    const cu = made(n);
    gpuBatch(() => {
        for (let r = 0; r < 3; r++) gpuLaunch(scale, n, u);
    });
    for (let r = 0; r < 3; r++) cpuScale(cu);
    if (!same(u, cu)) bad++;

    print(bad == 0 ? "rows: ok" : "rows: wrong " + bad);
}
