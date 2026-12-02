// a kernel on a block's shared memory called on the CPU, where there is no block. A direct call is an error
// (shared_cpu_call.ts); one through a function value is not seen until it runs: the program stops, saying so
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
    const fs: ((i: int, a: number[]) => void)[] = [k];
    fs[0](0, a);
}
