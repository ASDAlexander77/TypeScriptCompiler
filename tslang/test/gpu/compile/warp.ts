// A warp's builtins (docs/gpu.md), each for every GPU: lanes, shuffles of 4- and 8-byte values, votes
@kernel
function warps(i: int, a: number[], f: float[], ints: int[], masks: int[]) {
    const lane = gpuLaneIndex();
    const size = gpuWarpSize();
    let sum = a[i];
    for (let d = size >> 1; d > 0; d = d >> 1) sum += gpuShuffleDown(sum, d);
    a[i] = sum + gpuShuffle(a[i], 0) + gpuShuffleXor(a[i], 1);
    f[i] = gpuShuffle(f[i], lane + 1) + gpuShuffleXor(f[i], 2);
    ints[i] = gpuShuffleDown(ints[i], 3) + gpuShuffleUp(ints[i], 2) + gpuShuffle(7, 0);
    const mask = gpuBallot(a[i] > 0);
    if (gpuAll(ints[i] > 0) || gpuAny(f[i] < 0)) masks[i] = mask;
}

function main() {
    const a: number[] = [1, 2, 3];
    const f: float[] = [1, 2, 3];
    const ints: int[] = [1, 2, 3];
    const masks: int[] = [0, 0, 0];
    gpuLaunch(warps, 3, a, f, ints, masks);
}
