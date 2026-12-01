// A kernel on what its block shares: a shared array, the thread's and block's place, and barriers. Compiled for
// every GPU: NVIDIA's has a .shared array and bar.sync, Intel's SPIR-V is valid
// a block's sum: sums[block] = a[i] for the block's i < n, added up
@kernel
function blockSums(i: int, a: number[], sums: number[], n: int) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    // every thread of the block runs, the last block's past n too: those add 0
    tile[t] = i < n ? a[i] : 0;
    gpuBarrier();
    for (let s = gpuBlockSize() >> 1; s > 0; s = s >> 1) {
        if (t < s) {
            tile[t] = tile[t] + tile[t + s];
        }
        gpuBarrier();
    }

    if (t == 0) {
        sums[gpuBlockIndex()] = tile[0];
    }
}

function main() {
    const a: number[] = [1, 2, 3];
    const sums: number[] = [0];
    gpuLaunch(blockSums, 3, a, sums, 3);
}
