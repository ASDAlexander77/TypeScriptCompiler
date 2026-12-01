// gpuLaunch with the Math functions a kernel can use (docs/gpu.md), checked bit for bit against the same kernel
// run on the CPU, edge cases of Math.round and Math.sign included. Not in ctest: CI has no GPU.
@kernel
function apply(i: int, x: number[], y: number[]) {
    const v = x[i];
    const f = i % 8;
    if (f == 0) y[i] = Math.sqrt(Math.abs(v));
    else if (f == 1) y[i] = Math.floor(v);
    else if (f == 2) y[i] = Math.ceil(v);
    else if (f == 3) y[i] = Math.trunc(v);
    else if (f == 4) y[i] = Math.round(v);
    else if (f == 5) y[i] = Math.sign(v);
    else if (f == 6) y[i] = Math.fround(v);
    else y[i] = Math.abs(v);
}

function main() {
    const special: number[] = [2.5, -2.5, -0.4, 0.49999999999999994, -0.5, 0.5, 1e300, -1e-300, 0, -7.75];
    const x: number[] = [];
    for (let i = 0; i < 4000; i++) x.push(i < 80 ? special[i % special.length] : (i - 2000) / 7.3);
    const y: number[] = []; const cpu: number[] = [];
    for (let i = 0; i < x.length; i++) { y.push(0); cpu.push(0); }
    gpuLaunch(apply, x.length, x, y);
    for (let i = 0; i < x.length; i++) apply(i, x, cpu);
    let mismatches = 0;
    for (let i = 0; i < x.length; i++) {
        // the same value, and the same sign of a zero
        if (y[i] != cpu[i] || 1 / y[i] != 1 / cpu[i]) { mismatches++; print("mismatch at", i, x[i], y[i], cpu[i]); }
    }
    print("Math.round(", x[4], ") on the GPU =", y[4], "mismatches =", mismatches);
    assert(mismatches == 0);
}
