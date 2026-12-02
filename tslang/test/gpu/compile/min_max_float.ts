// Math.min and Math.max of floats: compared as floats, so the kernel has no 64-bit floats (the test fails on .f64)
@kernel
function k(i: int, a: float[], b: float[], out: float[]) {
    const lo: float = Math.min(a[i], b[i]);
    const hi: float = Math.max(a[i], b[i], lo);
    out[i] = hi - lo;
}

function main() {
    const a: float[] = [1, 2];
    const b: float[] = [3, 4];
    const out: float[] = [0, 0];
    gpuLaunch(k, 2, a, b, out);
}
