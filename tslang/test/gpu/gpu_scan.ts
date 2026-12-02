// A prefix sum (an inclusive scan) of a warp's builtins and a block's (docs/gpu.md): each warp scans its values
// with gpuShuffleUp, the block adds each warp's total before it (in shared memory), and a second launch adds each
// block's total before it. Needs a GPU and its driver, so it is not part of the test suite.
//
//   tslang --emit=exe gpu_scan.ts -o gpu_scan.exe     (or tslang --emit=jit gpu_scan.ts)

// out[i] = a[0] + ... + a[i] within the block; totals[b] = block b's sum
@kernel
function blockScan(i: int, n: int, a: int[], out: int[], totals: int[]) {
    const warps = gpuShared<int>(256);   // a warp's total each: at most 256 warps of one thread
    const lane = gpuLaneIndex();
    const w = gpuWarpSize();
    const t = gpuThreadIndex();
    const warp = (t / w) as int;

    let v = i < n ? a[i] : 0;
    for (let d = 1; d < w; d = d << 1) {
        const below = gpuShuffleUp(v, d);
        if (lane >= d) v += below;
    }

    if (lane == w - 1) warps[warp] = v;
    gpuBarrier();
    if (t == 0) {
        // the warps' totals, each the sum of those before it and its own
        const count = (gpuBlockSize() / w) as int;
        for (let k = 1; k < count; k++) warps[k] = warps[k] + warps[k - 1];
    }
    gpuBarrier();

    if (warp > 0) v += warps[warp - 1];
    out[i] = v;
    if (t == gpuBlockSize() - 1) totals[gpuBlockIndex()] = v;
}

// each block's values, plus the blocks' before it
@kernel
function addBefore(i: int, out: int[], before: int[]) {
    out[i] = out[i] + before[(i / 256) as int];
}

function main() {
    const n = 100000;   // 391 blocks, the last of 160 values
    const a: int[] = [];
    for (let i = 0; i < n; i++) a.push((i * 7) % 13 - 6);
    const out: int[] = [];
    for (let i = 0; i < n; i++) out.push(0);
    const blocks = Math.ceil(n / 256) as int;
    const totals: int[] = [];
    for (let b = 0; b < blocks; b++) totals.push(0);

    gpuLaunch(blockScan, n, n, a, out, totals);
    // the blocks' totals before each block: few, so on the CPU
    const before: int[] = [0];
    for (let b = 1; b < blocks; b++) before.push(before[b - 1] + totals[b - 1]);
    gpuLaunch(addBefore, n, out, before);

    let sum = 0;
    let wrong = 0;
    for (let i = 0; i < n; i++) {
        sum += a[i];
        if (out[i] != sum) wrong++;
    }
    print("scan of", n, ": out[n-1] =", out[n - 1], "expected", sum, "wrong =", wrong);
    assert(wrong == 0);
    print("scan: ok");
}
