// A kernel called on the CPU takes the CPU's arrays: a GpuArray is given to gpuLaunch (docs/gpu.md)
@kernel
function k(i: int, a: number[]) {
    a[i] = i;
}

function main() {
    const d = gpuArray<number>(4);
    k(0, d);
}
