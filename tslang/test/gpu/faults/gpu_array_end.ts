// a launch on a GpuArray nothing waits for: its fault is reported when the program ends
@kernel
function k(i: int, a: number[]) {
    a[i + 1] = i;
}

function main() {
    const a: number[] = [0, 0, 0, 0];
    const onGpu = gpuArray(a);
    gpuLaunch(k, 4, onGpu);
    print("before");
}
