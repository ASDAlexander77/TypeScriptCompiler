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

    // gpuMap's new array is written whole too
    const mapped = gpuMap(a, (x) => x + 1);
    bad = 0;
    for (let i = 0; i < n; i++) if (mapped[i] != a[i] + 1) bad++;
    check("gpuMap " + bad, bad == 0);

    print(wrong == 0 ? "write only: ok" : "write only: wrong " + wrong);
}
