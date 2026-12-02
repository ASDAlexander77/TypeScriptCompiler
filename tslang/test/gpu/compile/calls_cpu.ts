// a kernel cannot make a string: that is the CPU's heap (print of numbers and literal text works: print.ts)
@kernel
function k(i: int, a: int[], out: int[]) {
    const s = "n" + a[i];
    out[i] = s.length;
}

function main() {
    const a: int[] = [1, 2, 3];
    const out: int[] = [0, 0, 0];
    gpuLaunch(k, 3, a, out);
}
