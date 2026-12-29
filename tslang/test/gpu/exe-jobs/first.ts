// a kernel, compiled beside second.ts's (exe-jobs.cmake)
@kernel
function scale(i: int, a: float[], s: float) {
    a[i] = a[i] * s;
}

export function scaled(a: float[]) {
    gpuLaunch(scale, 3, a, 2);
}
