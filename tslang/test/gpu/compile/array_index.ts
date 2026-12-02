// A GpuArray's elements are the GPU's: the CPU reads them by gpuRead, not by indexing (docs/gpu.md)
@kernel
function k(i: int, a: number[]) {
    a[i] = i;
}

function main() {
    const d = gpuArray<number>(4);
    gpuLaunch(k, 4, d);
    print(d[0]);
}
