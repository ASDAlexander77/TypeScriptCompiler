// gpuReduce's threads each add up a different number of indices: a kernel that waits at gpuBarrier is refused
// a block's sum: sums[block] = a[i] for the block's i < n, added up
@kernel
function blockSums(i: int, a: number[], sums: number[], n: int): number {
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
    return 0;
}

function main() {
    const a: number[] = [1, 2];
    const sums: number[] = [0];
    const s = gpuReduce(blockSums, 2, a, sums, 2);
}
