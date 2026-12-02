// A GpuArray is made on the GPU the program's kernels run on: a program that launches none cannot make one
// (docs/gpu.md)
function main() {
    const d = gpuArray<number>(4);
    gpuFree(d);
}
