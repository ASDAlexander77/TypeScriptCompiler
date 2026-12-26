// the kernel of array_imported.ts
@kernel
function twice(i: int, y: float[]) {
    y[i] = y[i] + y[i];
}

export function run(y: GpuArray<float>, n: int) {
    gpuLaunch(twice, n, y);
}
