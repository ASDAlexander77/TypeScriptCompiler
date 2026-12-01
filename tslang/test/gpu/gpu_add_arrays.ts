// gpuLaunch (GPU prototype): c = a + b on the GPU, checked against the same kernel run on the CPU.
// Needs a GPU and its driver, so it is not part of the test suite.
//
//   NVIDIA:  tslang --emit=exe gpu_add_arrays.ts -o gpu_add_arrays.exe   (or tslang --emit=jit gpu_add_arrays.ts)
//   AMD:     set TSLANG_GPU_ARCH=gfx1100 (the GPU's own gfx name) and make ld.lld reachable (TSLANG_LLD,
//            next to tslang, the HIP SDK's bin, or PATH), then the same command; it runs through HIP
//   Intel:   set TSLANG_GPU_ARCH=intel; it runs through Level Zero (needs a GPU with fp64 for number[],
//            see gpu_add_ints.ts otherwise)

@kernel
function add(i: int, a: number[], b: number[], c: number[]) {
    c[i] = a[i] + b[i];
}

function main() {
    const n = 1000000;
    const a: number[] = [];
    const b: number[] = [];
    const c: number[] = [];
    const cpu: number[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i);
        b.push(2 * i);
        c.push(0);
        cpu.push(0);
    }

    // the GPU: n threads, thread i runs add(i, a, b, c)
    gpuLaunch(add, n, a, b, c);

    // the CPU: the same function, called as any other
    for (let i = 0; i < n; i++) add(i, a, b, cpu);

    let mismatches = 0;
    for (let i = 0; i < n; i++) if (c[i] != cpu[i]) mismatches++;

    print("c[0] =", c[0], "c[1] =", c[1], "c[n-1] =", c[n - 1], "mismatches =", mismatches);
    assert(mismatches == 0);
}
