// A GpuArray goes where the kernel has an array of its own elements (docs/gpu.md)
@kernel
function k(i: int, a: number[]) {
    a[i] = i;
}

function main() {
    const d = gpuArray<float>(4);
    gpuLaunch(k, 4, d);
}
