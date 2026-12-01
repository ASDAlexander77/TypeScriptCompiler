// Math.min, Math.max and Math.hypot of two or three numbers in kernels: compiled as they are (no array of the
// arguments, which a kernel cannot make), for every GPU; needing no default library
@kernel
function numbers(i: int, a: number[], b: number[], out: number[]) {
    out[i] = Math.min(a[i], b[i]) + Math.max(a[i], b[i], 1) + Math.hypot(a[i], b[i]);
}

function main() {
    const a: number[] = [1, 2];
    const b: number[] = [3, 4];
    const out: number[] = [0, 0];
    gpuLaunch(numbers, 2, a, b, out);
}
