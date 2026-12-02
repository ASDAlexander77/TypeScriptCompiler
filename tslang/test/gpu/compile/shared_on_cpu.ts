// a kernel on a block's shared memory called on the CPU, where there is no block: the program stops, saying so
@kernel
function k(i: int, a: number[]) {
    const tile = gpuShared<number>(256);
    tile[gpuThreadIndex()] = a[i];
    gpuBarrier();
    a[i] = tile[0];
}

function main() {
    const a: number[] = [1];
    print("block size", gpuBlockSize());
    k(0, a);
}
