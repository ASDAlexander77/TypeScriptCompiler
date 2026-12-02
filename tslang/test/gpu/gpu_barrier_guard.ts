// A kernel that waits at gpuBarrier runs on every thread of its last block, past n too, and its array accesses are
// guarded (docs/gpu.md): a read past an array's end gives 0, a write of a thread past n to the GPU's arrays is
// dropped (to the block's shared memory it is not), and so is a write past an array's end. So the kernels here do
// not check i < n. The arrays are longer than n, filled with -7 past it: a write of a thread past n would show.
// Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels).
//
//   tslang --emit=exe gpu_barrier_guard.ts -o gpu_barrier_guard.exe     (or tslang --emit=jit gpu_barrier_guard.ts)

// each block's sum, with no i < n: the last block's threads past n read 0 (a has n elements)
@kernel
function blockSums(i: int, a: number[], sums: number[]) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    tile[t] = a[i];
    gpuBarrier();
    for (let s = 128; s > 0; s = s >> 1) {
        if (t < s) tile[t] = tile[t] + tile[t + s];
        gpuBarrier();
    }
    if (t == 0) sums[gpuBlockIndex()] = tile[0];
}

// every thread writes out[i] and adds to counts[i]; a thread past n reads a[i] for its tile, which is there
// (a is longer than n), so the thread before it sees it
@kernel
function neighbours(i: int, a: number[], out: number[], counts: int[]) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    tile[t] = a[i];
    gpuBarrier();
    out[i] = t < 255 ? tile[t + 1] : -1;
    Atomics.add(counts, i, 1);
}

// a helper given the block's shared tile and a GPU array: its write to the tile is the thread's in any case, its
// write to the array only below n
function share(t: int, i: int, tile: number[], out: number[]) {
    tile[t] = i * 2;
    out[i] = i * 3;
}

@kernel
function viaHelper(i: int, out: number[], doubled: number[]) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    share(t, i, tile, out);
    gpuBarrier();
    doubled[i] = t < 255 ? tile[t + 1] : -1;
}

// the other ways to write: `+=` (a read and a write), Atomics.store and Atomics.compareExchange
@kernel
function otherWrites(i: int, added: number[], stored: int[], exchanged: int[]) {
    const tile = gpuShared<int>(256);
    tile[gpuThreadIndex()] = 1;
    gpuBarrier();
    added[i] += tile[gpuThreadIndex()];
    Atomics.store(stored, i, 5);
    Atomics.compareExchange(exchanged, i, -7, 9);
}

// the whole of a block's shared memory, 48 KB: the guard takes none of it
@kernel
function wholeShared(i: int, out: number[]) {
    const tile = gpuShared<number>(6144);
    const t = gpuThreadIndex();
    for (let k = t; k < 6144; k += 256) tile[k] = k;
    gpuBarrier();
    out[i] = tile[6143 - t];
}

// on a grid: the threads past w * h write nothing
@kernel
function gridFill(x: int, y: int, w: int, out: number[]) {
    const tile = gpuShared<number>(256);
    tile[gpuThreadIndex()] = x + y;
    gpuBarrier();
    out[y * w + x] = tile[gpuThreadIndex()];
}

function filled(length: int, below: int): number[] {
    const a: number[] = [];
    for (let i = 0; i < length; i++) a.push(i < below ? i : -7);
    return a;
}

function main() {
    const n = 1000;   // the last of 4 blocks has 232 threads past n

    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i);
    const sums: number[] = [0, 0, 0, 0];
    gpuLaunch(blockSums, n, a, sums);
    let total: number = 0;
    for (let b = 0; b < 4; b++) total += sums[b];
    print("block sums", sums[0], sums[3], "total", total);
    assert(total == n * (n - 1) / 2 && sums[3] == (768 + 999) * 232 / 2);

    // a: 0..n+299 (all there); out, counts: n of them, then -7
    const longA: number[] = [];
    for (let i = 0; i < n + 300; i++) longA.push(i);
    const out = filled(n + 300, n);
    const counts: int[] = [];
    for (let i = 0; i < n + 300; i++) counts.push(i < n ? 0 : -7);
    gpuLaunch(neighbours, n, longA, out, counts);
    let wrong = 0;
    for (let i = 0; i < n; i++) {
        const expected = i % 256 == 255 ? -1 : i + 1;
        if (out[i] != expected || counts[i] != 1) wrong++;
    }
    for (let i = n; i < n + 300; i++) if (out[i] != -7 || counts[i] != -7) wrong++;
    // out[n - 1] read the tile of the thread past n, which read a[n] = n
    print("neighbours wrong =", wrong, "out[n-1] =", out[n - 1]);
    assert(wrong == 0 && out[n - 1] == n);

    const viaOut = filled(n + 300, n);
    const doubled = filled(n + 300, n);
    gpuLaunch(viaHelper, n, viaOut, doubled);
    wrong = 0;
    for (let i = 0; i < n; i++) {
        if (viaOut[i] != i * 3) wrong++;
        if (doubled[i] != (i % 256 == 255 ? -1 : (i + 1) * 2)) wrong++;
    }
    for (let i = n; i < n + 300; i++) if (viaOut[i] != -7 || doubled[i] != -7) wrong++;
    print("helper wrong =", wrong);
    assert(wrong == 0);

    const added = filled(n + 300, n);
    const stored: int[] = [];
    const exchanged: int[] = [];
    for (let i = 0; i < n + 300; i++) { stored.push(-7); exchanged.push(-7); }
    gpuLaunch(otherWrites, n, added, stored, exchanged);
    wrong = 0;
    for (let i = 0; i < n + 300; i++) {
        const inside = i < n;
        if (added[i] != (inside ? i + 1 : -7)) wrong++;
        if (stored[i] != (inside ? 5 : -7)) wrong++;
        if (exchanged[i] != (inside ? 9 : -7)) wrong++;
    }
    print("other writes wrong =", wrong);
    assert(wrong == 0);

    const whole = filled(n + 300, n);
    gpuLaunch(wholeShared, n, whole);
    wrong = 0;
    for (let i = 0; i < n + 300; i++) if (whole[i] != (i < n ? 6143 - (i % 256) : -7)) wrong++;
    print("48 KB of shared memory: wrong =", wrong);
    assert(wrong == 0);

    // a 30 x 30 grid is 900 threads, in 4 blocks of 256
    const w = 30;
    const grid = filled(w * w + 300, 0);
    gpuLaunch(gridFill, [w, w], w, grid);
    wrong = 0;
    for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) if (grid[y * w + x] != x + y) wrong++;
    for (let i = w * w; i < w * w + 300; i++) if (grid[i] != -7) wrong++;
    print("grid wrong =", wrong);
    assert(wrong == 0);

    print("barrier guard: ok");
}
