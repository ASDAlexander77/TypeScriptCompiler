// An array a kernel writes at its index on every way through it and never reads is not copied to the GPU first:
// its kind says so (GpuRuntime.c's GPU_ARRAY_WRITES_ALL, 0x400000, with the elements' 8 bytes: 4194312); the array
// it only reads is GPU_ARRAY_READ_ONLY (0x10000 + 8: 65544). gpuReduce's kernel covers every index below its count
// (argv[1]: slot 1 + 1 in bits 24-30, 37748744); a grid's covers y * w + x, when its parameter w (argv[2], with
// GPU_ARRAY_WRITES_GRID 0x800000: 62914568) is the grid's width. gpu_write_only.ts runs them.
@kernel
function double(i: int, a: number[], out: number[]) {
    out[i] = a[i] * 2;
}

@kernel
function store(i: int, a: number[], out: number[]): number {
    out[i] = a[i] * 2;
    return a[i];
}

@kernel
function grid(x: int, y: int, w: int, out: number[]) {
    out[y * w + x] = x + y;
}

function main() {
    const a: number[] = [1, 2, 3];
    const out: number[] = [0, 0, 0];
    gpuLaunch(double, 3, a, out);
    gpuReduce(store, 3, a, out);
    gpuLaunch(grid, [3, 1], 3, out);
}
