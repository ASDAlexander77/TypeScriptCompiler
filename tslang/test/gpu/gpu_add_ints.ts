// gpuLaunch on int[]: no 64-bit floats in the kernel, so it also runs on a GPU without them (most Intel GPUs).
// Not in ctest: CI has no GPU. Intel: TSLANG_GPU_ARCH=intel (SPIR-V through Level Zero).
@kernel
function addi(i: int, a: int[], b: int[], c: int[]) {
    c[i] = a[i] + b[i];
}

function main() {
    const n = 100000;
    const a: int[] = []; const b: int[] = []; const c: int[] = [];
    for (let i = 0; i < n; i++) { a.push(i); b.push(3 * i); c.push(0); }
    gpuLaunch(addi, n, a, b, c);
    let mismatches = 0;
    for (let i = 0; i < n; i++) if (c[i] != 4 * i) mismatches++;
    print("c[1] =", c[1], "c[n-1] =", c[n - 1], "mismatches =", mismatches);
    assert(mismatches == 0);
}
