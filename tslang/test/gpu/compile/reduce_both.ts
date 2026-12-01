// gpuReduce of a number and of an int, and a kernel both gpuLaunch and gpuReduce run: an entry each
@kernel
function wide(i: int, a: number[]): number {
    return a[i];
}

@kernel
function counts(i: int, a: int[]): int {
    a[i] = 1;
    return a[i];
}

function main() {
    const n: number[] = [1];
    const w = gpuReduce(wide, 1, n);
    const k: int[] = [0];
    gpuLaunch(counts, 1, k);
    const t = gpuReduce(counts, 1, k);
}
