// gpuMatMul (docs/gpu.md) checked against the CPU: c = a·b, a·bᵀ and aᵀ·b, and c += each, of floats and of numbers,
// at sizes that fill the GPU's tiles and sizes that do not (1 x 1 x 1 to 1024 cubed), and of few rows (the kernel
// for those, and the sizes where it gives way to the tiles); from GpuArrays and a
// Float32Array; two products in a gpuBatch, the first's c the second's a; m, n or k of 0; and an m of more than
// 65535 tiles (a CUDA grid's y limit). Results are compared
// to a relative tolerance (the kernels fuse multiply-adds and sum in their own order): floats 1e-5 x k, numbers
// 1e-12 x k. Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles
// kernels on these). It prints:
//
//   matmul: ok
//
//   tslang --emit=exe gpu_matmul.ts -o gpu_matmul.exe     (or tslang --emit=jit gpu_matmul.ts)

let failed = false;

function values(count: int, step: int): number[] {
    const result: number[] = [];
    for (let i = 0; i < count; i++) result.push(((i * step) % 13) / 13.0 - 0.5);
    return result;
}

function floats(source: number[]): float[] {
    const result: float[] = [];
    for (const x of source) result.push(x);
    return result;
}

// form: 0 a·b, 1 a·bᵀ (b is n x k), 2 aᵀ·b (a is k x m)
function at(a: number[], i: int, p: int, m: int, k: int, form: int): number {
    return form == 2 ? a[p * m + i] : a[i * k + p];
}

function bt(b: number[], p: int, j: int, n: int, k: int, form: int): number {
    return form == 1 ? b[j * k + p] : b[p * n + j];
}

// got against the CPU's product (plus before, when accumulating)
function compare(what: string, got: number[], before: number[], a: number[], b: number[], m: int, n: int, k: int,
                 form: int, accumulate: boolean, tolerance: number) {
    if (failed) return;
    // every element of a small product; a large one's rows and columns at the edges, and every 7th
    const all = m * n * k <= 3000000;
    for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
            if (!all && i != 0 && i != m - 1 && j != 0 && j != n - 1 && (i * n + j) % 7 != 0) continue;
            let want: number = accumulate ? before[i * n + j] : 0;
            let scale: number = accumulate ? Math.abs(before[i * n + j]) : 0;
            for (let p = 0; p < k; p++) {
                const term = at(a, i, p, m, k, form) * bt(b, p, j, n, k, form);
                want += term;
                scale += Math.abs(term);
            }

            const error = Math.abs(got[i * n + j] - want) / Math.max(1, scale);
            if (!(error <= tolerance * Math.max(k, 1))) {
                print(`${what} ${m}x${n}x${k} form ${form}${accumulate ? " accumulate" : ""}: c[${i},${j}] = ${got[i * n + j]}, want ${want}`);
                failed = true;
                return;
            }
        }
    }
}

function productFloats(c: float[], a: float[], b: float[], m: int, n: int, k: int, form: int, accumulate: boolean) {
    if (form == 0 && !accumulate) gpuMatMul(c, a, b, m, n, k);
    else if (form == 0) gpuMatMul(c, a, b, m, n, k, { accumulate: true });
    else if (form == 1 && !accumulate) gpuMatMul(c, a, b, m, n, k, { transposeB: true });
    else if (form == 1) gpuMatMul(c, a, b, m, n, k, { transposeB: true, accumulate: true });
    else if (!accumulate) gpuMatMul(c, a, b, m, n, k, { transposeA: true });
    else gpuMatMul(c, a, b, m, n, k, { transposeA: true, accumulate: true });
}

function productNumbers(c: number[], a: number[], b: number[], m: int, n: int, k: int, form: int, accumulate: boolean) {
    if (form == 0 && !accumulate) gpuMatMul(c, a, b, m, n, k);
    else if (form == 0) gpuMatMul(c, a, b, m, n, k, { accumulate: true });
    else if (form == 1 && !accumulate) gpuMatMul(c, a, b, m, n, k, { transposeB: true });
    else if (form == 1) gpuMatMul(c, a, b, m, n, k, { transposeB: true, accumulate: true });
    else if (!accumulate) gpuMatMul(c, a, b, m, n, k, { transposeA: true });
    else gpuMatMul(c, a, b, m, n, k, { transposeA: true, accumulate: true });
}

function sizes(m: int, n: int, k: int) {
    const a = values(m * k, 7);
    const b = values(k * n, 5);
    const before = values(m * n, 3);
    for (let form = 0; form < 3; form++) {
        for (let pass = 0; pass < 2; pass++) {
            const accumulate = pass == 1;
            // c starts as garbage when it is only written: the kernel must not read it
            const start: number[] = [];
            for (let i = 0; i < m * n; i++) start.push(accumulate ? before[i] : 12345);

            const c = floats(start);
            productFloats(c, floats(a), floats(b), m, n, k, form, accumulate);
            const got: number[] = [];
            for (const x of c) got.push(x);
            compare("float", got, before, a, b, m, n, k, form, accumulate, 1e-5);

            const d: number[] = [];
            for (const x of start) d.push(x);
            productNumbers(d, a, b, m, n, k, form, accumulate);
            compare("number", d, before, a, b, m, n, k, form, accumulate, 1e-12);
        }
    }
}

function gpuArrays() {
    const m = 130;
    const n = 70;
    const k = 33;
    const a = values(m * k, 7);
    const b = values(k * n, 5);
    const zeros: number[] = [];
    for (let i = 0; i < m * n; i++) zeros.push(0);
    const da = gpuArray(a);
    const db = gpuArray(b);
    const dc = gpuArray<number>(m * n);
    gpuMatMul(dc, da, db, m, n, k);
    compare("GpuArray", gpuRead(dc), zeros, a, b, m, n, k, 0, false, 1e-12);

    // a Float32Array's view for c
    const fa = floats(a);
    const fb = floats(b);
    const t = new Float32Array(m * n);
    gpuMatMul(t, fa, fb, m, n, k);
    const got: number[] = [];
    for (let i = 0; i < m * n; i++) got.push(t[i]);
    compare("Float32Array", got, zeros, a, b, m, n, k, 0, false, 1e-5);
}

function batch() {
    // e = (a·b)·d, both in one gpuBatch: c stays on the GPU between them
    const m = 100;
    const k = 50;
    const n = 70;
    const p = 20;
    const a = values(m * k, 7);
    const b = values(k * n, 5);
    const d = values(n * p, 3);
    const c: number[] = [];
    const e: number[] = [];
    for (let i = 0; i < m * n; i++) c.push(0);
    for (let i = 0; i < m * p; i++) e.push(0);
    gpuBatch(() => {
        gpuMatMul(c, a, b, m, n, k);
        gpuMatMul(e, c, d, m, p, n);
    });
    const zeros: number[] = [];
    for (let i = 0; i < m * n; i++) zeros.push(0);
    compare("batch first", c, zeros, a, b, m, n, k, 0, false, 1e-12);
    compare("batch second", e, zeros, c, d, m, p, n, 0, false, 1e-12);
}

function empty() {
    // m or n of 0: nothing happens; k of 0: c = 0, or c as it was when accumulating (the arrays still hold their
    // matrices: a 2 x 4, b 4 x 3)
    const a = values(8, 7);
    const b = values(12, 5);
    const c: number[] = [5, 5, 5, 5, 5, 5];
    gpuMatMul(c, a, b, 0, 3, 4);
    gpuMatMul(c, a, b, 2, 0, 4);
    gpuMatMul(c, a, b, 2, 3, 0, { accumulate: true });
    for (const x of c) if (x != 5) { print(`empty: accumulate changed c to ${x}`); failed = true; }
    gpuMatMul(c, a, b, 2, 3, 0);
    for (const x of c) if (x != 0) { print(`empty: k of 0 left ${x}`); failed = true; }
}

function tall() {
    // more than 65535 tiles of rows (a CUDA grid's y limit): m = 65537 x 64, n = k = 1
    const m = 65537 * 64;
    const a = values(m, 7);
    const b: number[] = [2];
    const zeros: number[] = [];
    for (let i = 0; i < m; i++) zeros.push(0);
    const c = floats(zeros);
    gpuMatMul(c, floats(a), floats(b), m, 1, 1);
    const got: number[] = [];
    for (const x of c) got.push(x);
    compare("tall", got, zeros, a, b, m, 1, 1, 0, false, 1e-5);
}

function main() {
    sizes(1, 1, 1);
    sizes(7, 5, 3);
    // the kernel for few rows (m under 64, and at most 16 or n at most 4096), and on either side of where it ends
    sizes(1, 70, 5);
    sizes(16, 4100, 9);
    sizes(17, 4100, 3);
    sizes(33, 97, 129);
    sizes(63, 4096, 2);
    sizes(63, 4097, 2);
    sizes(64, 64, 64);
    sizes(65, 63, 129);
    sizes(300, 96, 37);
    sizes(1024, 1024, 1024);
    gpuArrays();
    batch();
    empty();
    tall();
    print(failed ? "matmul: FAILED" : "matmul: ok");
}
