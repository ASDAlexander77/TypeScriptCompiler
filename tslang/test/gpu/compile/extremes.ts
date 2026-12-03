// gpuMin and gpuMax: an entry of their own each (__gpu_reduce_min_<kernel>, __gpu_reduce_max_<kernel>), for floats
// and ints, their slots written with 32-bit cmpxchg loops (a number's are 64-bit, which Intel's SPIR-V has as an
// extension: gpu_extremes.ts runs them)
@kernel
function k(i: int, a: float[]): float {
    return a[i];
}

@kernel
function f(i: int, a: float[]): float {
    return a[i];
}

@kernel
function n(i: int, a: int[]): int {
    return a[i];
}

function main() {
    const a: float[] = [1, 2];
    const b: float[] = [1, 2];
    const c: int[] = [1, 2];
    print(gpuMin(k, 2, a), gpuMax(k, 2, a), gpuMin(f, 2, b), gpuMax(n, 2, c));
}
