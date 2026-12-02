// print in a kernel (docs/gpu.md): the call of its print site is a record in the device's __tslang_gpu_print, and
// the launch gives the runtime the host's replay first; a helper the kernel calls prints so too, and a barrier
// kernel's threads past n print nothing
function helper(x: number) {
    print("helper", x);
}

@kernel
function k(i: int, a: number[], f: float[]) {
    print("k", i, a[i], f[i], i > 1);
    helper(a[i]);
}

@kernel
function shared(i: int, a: number[]) {
    const tile = gpuShared<number>(256);
    tile[gpuThreadIndex()] = a[i];
    gpuBarrier();
    print("shared", tile[gpuThreadIndex()]);
}

function main() {
    const a: number[] = [1, 2, 3];
    const f: float[] = [1, 2, 3];
    gpuLaunch(k, 3, a, f);
    gpuLaunch(shared, 3, a);
}
