// A GpuArray made in a file that launches no kernel (#2535): another file of the program may launch one, so no
// table of kernels is given and the runtime takes the GPU the program's kernels run on, or the first one there is
// (docs/gpu.md)
function main() {
    const d = gpuArray<number>(4);
    gpuFree(d);
}
