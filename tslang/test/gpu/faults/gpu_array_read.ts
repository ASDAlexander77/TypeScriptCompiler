// a launch on a GpuArray does not wait for the kernel: its fault is reported at gpuRead, which waits
@kernel
function k(i: int, a: number[]) {
    a[i + 1] = i;
}

function main() {
    const a: number[] = [0, 0, 0, 0];
    const onGpu = gpuArray(a);
    gpuLaunch(k, 4, onGpu);
    print("before");
    gpuRead(onGpu, a);
    print("after");
}
