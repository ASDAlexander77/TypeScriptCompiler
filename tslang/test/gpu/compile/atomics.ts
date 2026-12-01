// Atomics on arrays in a kernel: 32-bit elements, so that Intel's SPIR-V needs no 64-bit atomics. a is only read;
// s, h and m are written, atomically, and go back to the CPU.
@kernel
function k(i: int, a: number[], s: float[], h: int[], m: u32[]) {
    Atomics.add(s, 0, a[i]);
    Atomics.add(h, i % 4, 1);
    Atomics.max(m, 0, i);
}

function main() {
    const a: number[] = [1, 2, 3, 4];
    const s: float[] = [0];
    const h: int[] = [0, 0, 0, 0];
    const m: u32[] = [0];
    gpuLaunch(k, 4, a, s, h, m);
}
