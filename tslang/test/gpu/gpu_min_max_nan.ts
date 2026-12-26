// Math.min and Math.max in kernels with NaN, zeros of either sign and infinities: every pair of them, and the least
// and the greatest of an array found by a loop, with a NaN at each place and with none. The same as on the CPU, in
// numbers and floats, on every GPU (Intel's gave the other number for a NaN, #2543). Needs a GPU and its driver, so
// it is not part of the test suite (test/gpu/CMakeLists.txt compiles it).
//
//   tslang --emit=exe gpu_min_max_nan.ts -o gpu_min_max_nan.exe     (or tslang --emit=jit gpu_min_max_nan.ts)

@kernel
function pairs(i: int, n: int, a: number[], f: float[], out: number[], floats: float[]) {
    const j = i % n, k = (i / n) | 0;
    out[i * 2] = Math.min(a[j], a[k]);
    out[i * 2 + 1] = Math.max(a[j], a[k]);
    floats[i * 2] = Math.min(f[j], f[k]);
    floats[i * 2 + 1] = Math.max(f[j], f[k]);
}

// row i's 64 numbers
@kernel
function rows(i: int, a: number[], f: float[], out: number[], floats: float[]) {
    let least = Infinity, most = -Infinity;
    for (let k = 0; k < 64; k++) {
        least = Math.min(least, a[i * 64 + k]);
        most = Math.max(most, a[i * 64 + k]);
    }
    out[i * 2] = least;
    out[i * 2 + 1] = most;
    let low: float = f[i * 64], high: float = f[i * 64];
    for (let k = 1; k < 64; k++) {
        low = Math.min(low, f[i * 64 + k]);
        high = Math.max(high, f[i * 64 + k]);
    }
    floats[i * 2] = low;
    floats[i * 2 + 1] = high;
}

// the same value, telling NaN and the zeros apart
function same(x: number, y: number): boolean {
    if (x != x) return y != y;
    return x == y && (x != 0 || 1 / x == 1 / y);
}

function main() {
    const a: number[] = [NaN, 0, -0, 1, -1, Infinity, -Infinity], f: float[] = [], n = a.length;
    for (const x of a) f.push(<float>x);
    const out: number[] = [], floats: float[] = [], cpu: number[] = [], cpuFloats: float[] = [];
    for (let i = 0; i < n * n * 2; i++) { out.push(9); floats.push(9); cpu.push(9); cpuFloats.push(9); }
    gpuLaunch(pairs, n * n, n, a, f, out, floats);
    for (let i = 0; i < n * n; i++) pairs(i, n, a, f, cpu, cpuFloats);
    let wrong = 0;
    for (let i = 0; i < out.length; i++) {
        if (!same(out[i], cpu[i])) wrong++;
        if (!same(floats[i], cpuFloats[i])) wrong++;
    }

    // row r has its NaN at place r, the last none
    const r: number[] = [], rf: float[] = [], got: number[] = [], gotFloats: float[] = [];
    for (let i = 0; i < 65 * 64; i++) {
        const x = i % 64 == (i / 64 | 0) ? NaN : (i * 7919 % 2003) - 1000.5;
        r.push(x);
        rf.push(<float>x);
    }
    for (let i = 0; i < 130; i++) { got.push(9); gotFloats.push(9); }
    gpuLaunch(rows, 65, r, rf, got, gotFloats);
    for (let row = 0; row < 65; row++) {
        let least = Infinity, most = -Infinity;
        for (let k = 0; k < 64; k++) {
            if (r[row * 64 + k] < least) least = r[row * 64 + k];
            if (r[row * 64 + k] > most) most = r[row * 64 + k];
        }
        if (!same(got[row * 2], row < 64 ? NaN : least)) wrong++;
        if (!same(got[row * 2 + 1], row < 64 ? NaN : most)) wrong++;
        if (!same(gotFloats[row * 2], row < 64 ? NaN : least)) wrong++;
        if (!same(gotFloats[row * 2 + 1], row < 64 ? NaN : most)) wrong++;
    }
    print(wrong == 0 ? "min max nan: ok" : "WRONG: " + wrong);
}
