// gpuReduce: a float kernel (so that Intel's SPIR-V needs no 64-bit atomics) whose values are added up. The sums go
// first, never kept by gpuBatch (0x20000 over their element size), then n, then a, only read (0x10000).
@kernel
function k(i: int, a: float[]): float {
    return a[i] * a[i];
}

function main() {
    const a: float[] = [1, 2, 3, 4];
    const s = gpuReduce(k, 4, a);
}
