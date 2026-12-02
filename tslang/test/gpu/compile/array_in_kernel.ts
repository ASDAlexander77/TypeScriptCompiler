// gpuArray and the rest are for the CPU's code (docs/gpu.md)
@kernel
function k(i: int, a: number[]) {
    const d = gpuArray<number>(4);
    a[i] = i;
}

function main() {
    const a: number[] = [1, 2];
    gpuLaunch(k, 2, a);
}
