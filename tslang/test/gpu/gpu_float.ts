// gpuLaunch on float[] (32-bit floats, docs/gpu.md): the kernel's arithmetic and its Math calls stay 32-bit as
// long as the values are kept in floats, so it also runs on a GPU without 64-bit floats. Checked bit for bit
// against the CPU. Not in ctest: CI has no GPU.
@kernel
function k(i: int, a: float[], b: float[], c: float[], s: float) {
    const v: float = a[i];
    const f: float = Math.floor(v);
    const r: float = Math.sqrt(v);
    const m: float = v * s;
    b[i] = f + m;
    c[i] = r;
}

function main() {
    const n = 100000;
    const a: float[] = []; const b: float[] = []; const c: float[] = [];
    for (let i = 0; i < n; i++) { a.push(i * 0.37); b.push(0); c.push(0); }
    const s: float = 0.5;
    gpuLaunch(k, n, a, b, c, s);
    let mismatches = 0;
    for (let i = 0; i < n; i++) {
        const v: float = a[i];
        const f: float = Math.floor(v);
        const r: float = Math.sqrt(v);
        const m: float = v * s;
        const e: float = f + m;
        if (b[i] != e || c[i] != r) mismatches++;
    }
    print("c[5] =", c[5], "mismatches =", mismatches);
    assert(mismatches == 0);
}
