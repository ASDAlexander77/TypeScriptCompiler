// Math.min, Math.max and Math.hypot of two or three numbers in kernels (docs/gpu.md), compiled as they are, not as a
// call with an array of the arguments: on the GPU the same results as the same kernels on the CPU, NaNs and zeros
// of either sign included. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt
// compiles kernels on these).
//
//   tslang --emit=exe gpu_min_max.ts -o gpu_min_max.exe     (or tslang --emit=jit gpu_min_max.ts)

@kernel
function numbers(i: int, a: number[], b: number[], c: number[], out: number[]) {
    out[i * 5] = Math.min(a[i], b[i]);
    out[i * 5 + 1] = Math.max(a[i], b[i]);
    out[i * 5 + 2] = Math.min(a[i], b[i], c[i]);
    out[i * 5 + 3] = Math.hypot(a[i], b[i]);
    out[i * 5 + 4] = Math.hypot(a[i], b[i], c[i]);
}

// floats: min and max as floats, so this kernel has no 64-bit floats
@kernel
function floats(i: int, a: float[], b: float[], out: float[]) {
    const lo: float = Math.min(a[i], b[i]);
    const hi: float = Math.max(a[i], b[i]);
    out[i * 2] = lo;
    out[i * 2 + 1] = hi;
}

// the same value, telling NaN and the zeros apart
function same(x: number, y: number) {
    if (x != x) return y != y;
    return x == y && (x != 0 || 1 / x == 1 / y);
}

function main() {
    const special = [0, -0, 1, -1, NaN, Infinity, -Infinity, 1e200, -3e-200, 2.5];
    const n = 20000;
    const a: number[] = [];
    const b: number[] = [];
    const c: number[] = [];
    for (let i = 0; i < n; i++) {
        a.push(i < 100 ? special[i % 10] : (i * 7919 % 2003) - 1000.5);
        b.push(i < 100 ? special[(i / 10) | 0] : (i * 104729 % 1999) - 999.25);
        c.push(i < 100 ? special[(i * 3) % 10] : (i % 17) * 0.125);
    }

    const out: number[] = [];
    const cpu: number[] = [];
    for (let i = 0; i < n * 5; i++) {
        out.push(7);
        cpu.push(7);
    }

    gpuLaunch(numbers, n, a, b, c, out);
    for (let i = 0; i < n; i++) numbers(i, a, b, c, cpu);
    let wrong = 0;
    for (let i = 0; i < n * 5; i++) if (!same(out[i], cpu[i])) wrong++;
    print("numbers wrong =", wrong, "min(0, -0) on the GPU is -0:", 1 / out[1 * 5] < 0);
    assert(wrong == 0);

    const af: float[] = [];
    const bf: float[] = [];
    const outF: float[] = [];
    const cpuF: float[] = [];
    for (let i = 0; i < n; i++) {
        af.push(a[i]);
        bf.push(b[i]);
        outF.push(7);
        outF.push(7);
        cpuF.push(7);
        cpuF.push(7);
    }

    gpuLaunch(floats, n, af, bf, outF);
    for (let i = 0; i < n; i++) floats(i, af, bf, cpuF);
    let wrongF = 0;
    for (let i = 0; i < n * 2; i++) if (!same(outF[i], cpuF[i])) wrongF++;
    print("floats wrong =", wrongF);
    assert(wrongF == 0);

    print("min max: ok");
}
