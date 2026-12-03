// An array a kernel writes at its index on every way through it and never reads is not copied to the GPU first:
// its kind says so (GpuRuntime.c's GPU_ARRAY_WRITES_ALL, 0x400000, with the elements' 8 bytes: 4194312); the array
// it only reads is GPU_ARRAY_READ_ONLY (0x10000 + 8: 65544). gpu_write_only.ts runs them.
@kernel
function double(i: int, a: number[], out: number[]) {
    out[i] = a[i] * 2;
}

function main() {
    const a: number[] = [1, 2, 3];
    const out: number[] = [0, 0, 0];
    gpuLaunch(double, 3, a, out);
}
