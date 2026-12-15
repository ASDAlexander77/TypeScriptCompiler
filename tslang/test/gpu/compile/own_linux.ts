// -mm=own on Linux: kernels that own's passes give a try with no catch (the cleanups of its values on an exception's
// way), which Itanium marks with ts.internal.eh_try: the marks are left out of the GPU's code, nothing is thrown there
// (gpu_scan.ts's kernel, without the default library)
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
    const n = 512;
    const a: int[] = [];
    const out: int[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i % 3);
        out.push(0);
    }
    const totals: int[] = [0, 0];
    gpuLaunch(blockScan, n, n, a, out, totals);
}
