// gpuReduce's threads each add up a different number of indices: a kernel that uses a warp's builtins is not one
@kernel
function k(i: int, a: number[]): number {
    return gpuShuffle(a[i], 0);
}

function main() {
    const a: number[] = [1, 2, 3];
    print(gpuReduce(k, 3, a));
}
