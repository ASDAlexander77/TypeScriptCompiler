// gpuMap, gpuFilter, gpuSort with a compare and with values, and a @kernel function given a callback: their
// kernels compile for the GPU (gpu_callbacks.ts runs them)
function square(x: number): number {
    return x * x;
}

@kernel
function apply(i: int, a: number[], out: number[], f: (x: number) => number) {
    out[i] = f(a[i]);
}

function main() {
    const a: number[] = [5, 3, 9];
    const scale = 2;
    const doubled = gpuMap(a, (x) => x * scale);
    const big = gpuFilter(doubled, (x: number, i: int) => x > 6 && i > 0);
    gpuSort(big, (x, y) => y - x);
    const keys: int[] = [3, 1, 2];
    gpuSort(keys, a);
    const out: number[] = [0, 0, 0];
    gpuLaunch(apply, 3, a, out, square);
}
