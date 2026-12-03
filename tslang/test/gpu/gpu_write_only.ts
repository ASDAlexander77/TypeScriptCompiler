// Arrays a kernel only writes (docs/gpu.md, "What a launch costs"): one whose element of the kernel's index is
// written on every way through it, and none of whose elements are read, is not copied to the GPU first when the
// launch has a thread for each element. The others are: written only on some ways, written at another index, read
// too, or a launch of fewer threads than the array has elements (whose elements past those keep their values).
// TSLANG_GPU_PROFILE=1 shows the bytes each launch copies in. Needs a GPU and its driver, so it is not part of the
// test suite (test/gpu/compile/write_only.ts compiles its kernels). It prints:
//
//   write only: ok
//
//   tslang --emit=exe gpu_write_only.ts -o gpu_write_only.exe     (or tslang --emit=jit gpu_write_only.ts)

@kernel
function double(i: int, a: number[], out: number[]) {
    out[i] = a[i] * 2;
}

@kernel
function branches(i: int, a: number[], out: number[]) {
    if (a[i] > 0) {
        out[i] = 1;
    } else {
        out[i] = -1;
    }
}

@kernel
function some(i: int, a: number[], out: number[]) {
    if (a[i] > 0) {
        out[i] = a[i];
    }
}

@kernel
function shifted(i: int, a: number[], out: number[]) {
    if (i + 1 < out.length) {
        out[i + 1] = a[i];
    }
}

@kernel
function accumulate(i: int, a: number[], out: number[]) {
    out[i] = out[i] + a[i];
}

@kernel
function pairs(i: int, a: number[], out: int[]) {
    out[i] = i * 3;
}

// double with the written array first
@kernel
function reversed(i: int, out: number[], a: number[]) {
    out[i] = a[i] * 2;
}

@kernel
function early(i: int, a: number[], out: number[]) {
    if (a[i] < 0) {
        return;
    }
    out[i] = a[i];
}

@kernel
function looped(i: int, a: number[], out: number[]) {
    for (let j = 0; j < a[i]; j++) {
        out[i] = j;
    }
}

@kernel
function store(i: int, a: number[], out: number[]): number {
    out[i] = a[i] * 2;
    return a[i];
}

@kernel
function grid(x: int, y: int, w: int, out: number[]) {
    out[y * w + x] = x + y;
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 100000;
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i % 2 == 0 ? i : -i);

    // every element written: what was in it before does not matter
    const out: number[] = [];
    for (let i = 0; i < n; i++) out.push(7);
    gpuLaunch(double, n, a, out);
    let bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != a[i] * 2) bad++;
    check("double " + bad, bad == 0);

    gpuLaunch(branches, n, a, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (a[i] > 0 ? 1 : -1)) bad++;
    check("both branches " + bad, bad == 0);

    const ints: int[] = [];
    for (let i = 0; i < n; i++) ints.push(5);
    gpuLaunch(pairs, n, a, ints);
    bad = 0;
    for (let i = 0; i < n; i++) if (ints[i] != i * 3) bad++;
    check("ints " + bad, bad == 0);

    // some elements written: the others keep their values
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(some, n, a, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (a[i] > 0 ? a[i] : 7)) bad++;
    check("some " + bad, bad == 0);

    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(shifted, n, a, out);
    bad = out[0] == 7 ? 0 : 1;
    for (let i = 1; i < n; i++) if (out[i] != a[i - 1]) bad++;
    check("shifted " + bad, bad == 0);

    // read too
    for (let i = 0; i < n; i++) out[i] = 1;
    gpuLaunch(accumulate, n, a, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != 1 + a[i]) bad++;
    check("accumulate " + bad, bad == 0);

    // fewer threads than elements: the rest keep theirs
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(double, n / 2, a, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (i < n / 2 ? a[i] * 2 : 7)) bad++;
    check("half the threads " + bad, bad == 0);

    // in gpuBatch: not copied in at its first launch either, and what the next launch reads is what the first wrote
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuBatch(() => {
        gpuLaunch(double, n, a, out);
        gpuLaunch(accumulate, n, a, out);
    });
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != a[i] * 3) bad++;
    check("gpuBatch " + bad, bad == 0);

    // in gpuBatch, the same array given twice, written whole and read: one copy on the GPU, so it is copied in
    for (let i = 0; i < n; i++) out[i] = i;
    gpuBatch(() => {
        gpuLaunch(double, n, out, out);
    });
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != i * 2) bad++;
    check("gpuBatch, the array read too " + bad, bad == 0);
    for (let i = 0; i < n; i++) out[i] = i;
    gpuBatch(() => {
        gpuLaunch(reversed, n, out, out);
    });
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != i * 2) bad++;
    check("gpuBatch, the array read too, the other order " + bad, bad == 0);

    // an early return, a loop that may not run: copied in
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(early, n, a, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (a[i] < 0 ? 7 : a[i])) bad++;
    check("early return " + bad, bad == 0);
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(looped, n, a, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (i % 2 == 0 && i > 0 ? i - 1 : 7)) bad++;
    check("loop " + bad, bad == 0);

    // gpuReduce's kernel writing an array, of more indices than it has threads; a grid's kernel
    for (let i = 0; i < n; i++) out[i] = 7;
    const total = gpuReduce(store, n, a, out);
    let cpuTotal: number = 0;
    bad = 0;
    for (let i = 0; i < n; i++) {
        cpuTotal += a[i];
        if (out[i] != a[i] * 2) bad++;
    }
    check("gpuReduce writing " + bad + " " + total, bad == 0 && total == cpuTotal);
    const w = 400;
    const h = 250;
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(grid, [w, h], w, out);
    bad = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (out[y * w + x] != x + y) bad++;
    check("grid " + bad, bad == 0);

    // copied in after all: a grid of fewer rows than the array has, one whose width is not the kernel's w, and
    // gpuReduce over fewer indices; the elements past those keep theirs
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(grid, [w, h / 2], w, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (i < w * (h / 2) ? (i % w) + Math.floor(i / w) : 7)) bad++;
    check("grid of fewer rows " + bad, bad == 0);
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuLaunch(grid, [w / 2, h], w, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (i % w < w / 2 ? (i % w) + Math.floor(i / w) : 7)) bad++;
    check("grid narrower than its w " + bad, bad == 0);
    for (let i = 0; i < n; i++) out[i] = 7;
    gpuReduce(store, n / 2, a, out);
    bad = 0;
    for (let i = 0; i < n; i++) if (out[i] != (i < n / 2 ? a[i] * 2 : 7)) bad++;
    check("gpuReduce over half " + bad, bad == 0);

    // gpuMap's new array is written whole too
    const mapped = gpuMap(a, (x) => x + 1);
    bad = 0;
    for (let i = 0; i < n; i++) if (mapped[i] != a[i] + 1) bad++;
    check("gpuMap " + bad, bad == 0);

    print(wrong == 0 ? "write only: ok" : "write only: wrong " + wrong);
}
