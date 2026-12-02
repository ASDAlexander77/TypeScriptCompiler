// a kernel on a block's shared memory, through a helper, called on the CPU, where there is no block: an error
// (docs/gpu.md). The kernel's own call of the helper is the GPU's, and fine.
function blockTotal(t: int, tile: number[]): number {
    gpuBarrier();
    return tile[0] + t;
}

@kernel
function k(i: int, a: number[]) {
    const tile = gpuShared<number>(256);
    tile[gpuThreadIndex()] = a[i];
    a[i] = blockTotal(gpuThreadIndex(), tile);
}

function main() {
    const a: number[] = [1];
    k(0, a);
}
