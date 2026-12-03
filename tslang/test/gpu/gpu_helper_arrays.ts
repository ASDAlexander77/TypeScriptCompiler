// Functions a kernel calls that make arrays of a constant length (docs/gpu.md, "Arrays a kernel makes"): the GPU
// runs them as it runs the kernel's own, and the CPU too, with the same results. Needs a GPU and its driver, so it
// is not part of the test suite (test/gpu/compile/helper_array.ts compiles one). It prints:
//
//   helper arrays: ok
//
//   tslang --emit=exe gpu_helper_arrays.ts -o gpu_helper_arrays.exe     (or tslang --emit=jit gpu_helper_arrays.ts)

function powers(x: number): number {
    const t = new Array<number>(4);
    for (let j = 0; j < 4; j++) t[j] = j == 0 ? 1 : t[j - 1] * x;
    let s: number = 0;
    for (let j = 0; j < 4; j++) s += t[j];
    return s;
}

function histogram(x: int): int {
    const counts = new Array<int>(10);
    let v = x;
    while (v > 0) {
        counts[v % 10]++;
        v = Math.floor(v / 10);
    }
    let most: int = 0;
    for (let d = 1; d < 10; d++) if (counts[d] > counts[most]) most = d;
    return most;
}

function flags(x: int): int {
    const seen = new Array<boolean>(8);
    for (let j = 0; j < 8; j++) if ((x >> j) & 1) seen[j] = true;
    let count: int = 0;
    for (let j = 0; j < 8; j++) if (seen[j]) count++;
    return count;
}

@kernel
function k(i: int, a: number[], out: number[], digits: int[], bits: int[]) {
    out[i] = powers(a[i]);
    digits[i] = histogram(i);
    bits[i] = flags(i);
}

function main() {
    const n = 10000;
    const a: number[] = [];
    const out: number[] = [];
    const digits: int[] = [];
    const bits: int[] = [];
    for (let i = 0; i < n; i++) {
        a.push((i % 7) * 0.5);
        out.push(0);
        digits.push(0);
        bits.push(0);
    }
    gpuLaunch(k, n, a, out, digits, bits);
    let bad = 0;
    for (let i = 0; i < n; i++) {
        if (out[i] != powers(a[i]) || digits[i] != histogram(i) || bits[i] != flags(i)) bad++;
    }

    // from an arrow kernel and gpuMap's function too
    const arrowOut: number[] = [];
    arrowOut.length = n;
    gpuLaunch((i: int) => {
        arrowOut[i] = powers(a[i]) + flags(i);
    }, n);
    const mapped = gpuMap(a, (x) => powers(x) * 2);
    for (let i = 0; i < n; i++) {
        if (arrowOut[i] != powers(a[i]) + flags(i) || mapped[i] != powers(a[i]) * 2) bad++;
    }
    print(bad == 0 ? "helper arrays: ok" : "helper arrays: wrong " + bad);
}
