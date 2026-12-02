// A warp's builtins (docs/gpu.md): gpuLaneIndex, gpuWarpSize, gpuShuffle, gpuShuffleDown, gpuShuffleXor,
// gpuBallot, gpuAll, gpuAny. A kernel that uses them runs on every thread of its blocks, as a barrier kernel: the
// arrays here are longer than n, and past n a thread's writes are dropped and it is in no vote. Its shuffled values
// are its own to give, so the kernels give 0 past n. Needs a GPU and its driver, so it is not part of the test
// suite (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe gpu_warp.ts -o gpu_warp.exe     (or tslang --emit=jit gpu_warp.ts)

// each warp's sum, by halving: lane 0 has it; the warp's first index is i - lane
@kernel
function warpSums(i: int, n: int, a: number[], sums: number[]) {
    let v = i < n ? a[i] : 0;
    for (let d = gpuWarpSize() >> 1; d > 0; d = d >> 1) v += gpuShuffleDown(v, d);
    if (gpuLaneIndex() == 0) sums[i] = v;
}

// lanes and sizes as the block's threads give them (blocks of 256, warps a power of two)
@kernel
function lanes(i: int, lane: int[], size: int[]) {
    lane[i] = gpuLaneIndex();
    size[i] = gpuWarpSize();
}

// shuffles of each kind and size: the warp's first value, a neighbour's, and floats and ints
@kernel
function shuffles(i: int, first: number[], swapped: number[], floats: float[], ints: int[]) {
    first[i] = gpuShuffle(i * 1.5, 0);
    swapped[i] = gpuShuffleXor(i * 1.0, 1);
    floats[i] = gpuShuffle(i * 0.5 as float, gpuLaneIndex() + 1);
    ints[i] = gpuShuffleDown(i * 2, 1);
}

// votes, of the threads below n: the lanes whose value is odd, whether all are below 990, whether any is 995
@kernel
function votes(i: int, a: int[], odd: int[], allBelow: int[], anyIs: int[]) {
    const v = a[i];
    const mask = gpuBallot(v % 2 == 1);
    const all = gpuAll(v < 990);
    const any = gpuAny(v == 995);
    odd[i] = mask;
    allBelow[i] = all ? 1 : 0;
    anyIs[i] = any ? 1 : 0;
}

// a shuffle within lanes that run here: the even lanes swap with the even lane two away (lane ^ 2)
@kernel
function evenSwap(i: int, out: int[]) {
    out[i] = -1;
    if (gpuLaneIndex() % 2 == 0) out[i] = gpuShuffleXor(i, 2);
}

function filled(length: int, below: int, value: int): int[] {
    const a: int[] = [];
    for (let i = 0; i < length; i++) a.push(i < below ? value : -7);
    return a;
}

function main() {
    const n = 1000;   // the last warp of 32 has 8 threads below n
    const a: number[] = [];
    for (let i = 0; i < n + 300; i++) a.push(i < n ? i : 1000000);
    const sums: number[] = [];
    for (let i = 0; i < n + 300; i++) sums.push(-7);
    gpuLaunch(warpSums, n, n, a, sums);

    const lane = filled(n + 300, n, 0);
    const size = filled(n + 300, n, 0);
    gpuLaunch(lanes, n, lane, size);
    const w = size[0];
    let wrong = 0;
    for (let i = 0; i < n; i++) if (size[i] != w || lane[i] != i % w) wrong++;
    for (let i = n; i < n + 300; i++) if (lane[i] != -7 || size[i] != -7) wrong++;
    print("warp size", w, "lanes wrong =", wrong);
    assert(wrong == 0 && (w == 8 || w == 16 || w == 32 || w == 64));

    // a warp's sum: of its indices below n
    wrong = 0;
    for (let first = 0; first < n; first += w) {
        let expected = 0;
        for (let k = first; k < first + w && k < n; k++) expected += k;
        if (sums[first] != expected) wrong++;
    }
    for (let i = n; i < n + 300; i++) if (sums[i] != -7) wrong++;
    print("warp sums wrong =", wrong, "last =", sums[n - n % w]);
    assert(wrong == 0);

    const first: number[] = [];
    const swapped: number[] = [];
    const floats: float[] = [];
    const ints: int[] = [];
    for (let i = 0; i < n; i++) { first.push(0); swapped.push(0); floats.push(0); ints.push(0); }
    gpuLaunch(shuffles, n, first, swapped, floats, ints);
    wrong = 0;
    for (let i = 0; i < n; i++) {
        const l = i % w;
        if (first[i] != (i - l) * 1.5) wrong++;
        if (swapped[i] != (i ^ 1)) wrong++;
        // lane + 1 modulo the warp's size; a thread past n (in the last warp) gives its own value too
        const source = i - l + (l + 1) % w;
        if (floats[i] != source * 0.5) wrong++;
        // lane + 1, a thread's own at the warp's end
        if (ints[i] != (l == w - 1 ? i : i + 1) * 2) wrong++;
    }
    print("shuffles wrong =", wrong, "floats[31] =", floats[31]);
    assert(wrong == 0);

    // the values: their index, 990..999 in the last warps; past n 1001 (odd, not below 990), which no vote sees
    const values = filled(n + 300, n, 0);
    for (let i = 0; i < n + 300; i++) values[i] = i < n ? i : 1001;
    const odd = filled(n + 300, n, 0);
    const allBelow = filled(n + 300, n, 0);
    const anyIs = filled(n + 300, n, 0);
    gpuLaunch(votes, n, values, odd, allBelow, anyIs);
    wrong = 0;
    for (let i = 0; i < n; i++) {
        const start = i - i % w;
        let mask = 0;
        let all = 1;
        let any = 0;
        for (let k = start; k < start + w && k < n; k++) {
            if (k % 2 == 1) mask = mask | (1 << (k - start));
            if (!(k < 990)) all = 0;
            if (k == 995) any = 1;
        }
        if (odd[i] != mask || allBelow[i] != all || anyIs[i] != any) wrong++;
    }
    for (let i = n; i < n + 300; i++) if (odd[i] != -7) wrong++;
    print("votes wrong =", wrong, "odd[0] =", odd[0], "anyIs[999] =", anyIs[999]);
    assert(wrong == 0);

    const even = filled(n + 300, n, 0);
    gpuLaunch(evenSwap, n, even);
    wrong = 0;
    for (let i = 0; i < n; i++) {
        if (even[i] != (i % 2 == 0 ? i ^ 2 : -1)) wrong++;
    }
    print("even swap wrong =", wrong);
    assert(wrong == 0);

    print("warp: ok");
}
