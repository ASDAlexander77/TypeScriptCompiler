// gpuReduce runs a kernel in blocks of its own: one with a { block } is an error (docs/gpu.md)
@kernel({ block: 64 })
function k(i: int, a: number[]): number {
    return a[i];
}

function main() {
    const a: number[] = [1, 2];
    print(gpuReduce(k, 2, a));
}
