// gpuScan and gpuSort: kernels of their own per element type (a block scan, its offsets; a bitonic step, the padded
// copy and back), for numbers, floats and ints; Math.min, Math.max and Math.hypot of five and of a spread array in a
// kernel, with no call that allocates. Intel's SPIR-V valid.
@kernel
function k(i: int, a: number[], out: number[]) {
    out[i] = Math.min(a[0], a[1], a[2], a[3], a[4]) + Math.max(a[0], a[1], a[2], a[3], a[4]) +
             Math.hypot(a[0], a[1], a[2], a[3], a[4]) + Math.max(...a) + Math.hypot(...a);
}

function main() {
    const a: number[] = [3, 1, 2, 5, 4];
    const f: float[] = [3, 1, 2];
    const n: int[] = [3, 1, 2];
    const out: number[] = [0];
    gpuLaunch(k, 1, a, out);
    gpuScan(a);
    gpuSort(a);
    gpuScan(f);
    gpuSort(f);
    gpuScan(n);
    gpuSort(n);
}
