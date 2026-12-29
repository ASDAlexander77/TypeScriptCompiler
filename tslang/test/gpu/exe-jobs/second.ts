// a kernel on its block's shared memory, compiled beside first.ts's (exe-jobs.cmake)
@kernel
function blockSums(i: int, a: number[], sums: number[], n: int) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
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

export function sum(a: number[], sums: number[]) {
    gpuLaunch(blockSums, 3, a, sums, 3);
}
