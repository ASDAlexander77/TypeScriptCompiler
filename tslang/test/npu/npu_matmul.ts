// npuMatMul (docs/npu.md): f16 products on the NPU, every form, square and not, compared with the CPU's sums of the
// same f16 values in numbers. The NPU sums in f16 too, so the check is relative to the largest |c|: 1e-2 x 2^-10 x k.
// Needs an NPU (test/npu/CMakeLists.txt runs it only when TSLANG_NPU_TESTS is set).
function halvesOf(n: int, seed: int): f16[] {
    const result: f16[] = [];
    for (let i = 0; i < n; i++) {
        const v: number = ((i * 7 + seed) % 13) / 13.0 - 0.5;
        result.push(v as f16);
    }
    return result;
}

// c = a·b (form 0), a·bᵀ (1), aᵀ·b (2) on the CPU
function reference(a: f16[], b: f16[], m: int, n: int, k: int, form: int): number[] {
    const c: number[] = [];
    for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
            let sum = 0.0;
            for (let p = 0; p < k; p++) {
                const x: number = form == 2 ? a[p * m + i] : a[i * k + p];
                const y: number = form == 1 ? b[j * k + p] : b[p * n + j];
                sum += x * y;
            }
            c.push(sum);
        }
    }
    return c;
}

function check(m: int, n: int, k: int, form: int): boolean {
    const a = halvesOf(m * k, 1);
    const b = halvesOf(k * n, 5);
    const c = halvesOf(m * n, 3); // overwritten
    if (form == 0) npuMatMul(c, a, b, m, n, k);
    else if (form == 1) npuMatMul(c, a, b, m, n, k, { transposeB: true });
    else npuMatMul(c, a, b, m, n, k, { transposeA: true });

    const r = reference(a, b, m, n, k, form);
    let largest = 0.0;
    for (let i = 0; i < m * n; i++) if (Math.abs(r[i]) > largest) largest = Math.abs(r[i]);
    let worst = 0.0;
    for (let i = 0; i < m * n; i++) {
        const got: number = c[i];
        const error = Math.abs(got - r[i]);
        if (error > worst) worst = error;
    }

    const allowed = largest * 0.01 * k / 1024.0 + 0.002;
    const ok = worst <= allowed;
    print(m, n, k, form, ok ? "ok" : "WRONG", worst, allowed);
    return ok;
}

function main() {
    let failed = 0;
    for (const form of [0, 1, 2]) {
        if (!check(64, 64, 64, form)) failed++;
        if (!check(96, 64, 200, form)) failed++;
        if (!check(1, 512, 300, form)) failed++;
    }

    if (!check(256, 256, 256, 0)) failed++;

    // k of 0: c is zeros (the empty sum); m or n of 0: nothing
    const c = halvesOf(4, 0);
    const empty: f16[] = [];
    npuMatMul(c, empty, empty, 2, 2, 0);
    let zeros = true;
    for (let i = 0; i < 4; i++) if (c[i] != 0) zeros = false;
    print("k = 0", zeros ? "ok" : "WRONG");
    if (!zeros) failed++;

    print(failed == 0 ? "all ok" : "FAILED");
    if (failed != 0) throw "npuMatMul failed";
}
