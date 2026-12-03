// Functions of numbers that call themselves, deep (docs/gpu.md, "Functions that call themselves"): each is a loop
// over a stack of its own on the GPU, as deep as its frames fit in 16 KB a thread (tslang/gpu.cpp's
// stackKernelRecursion), not the GPU's own calls (CUDA's stack, 1 KB a thread, ended at about 40 calls; Intel's
// code gave wrong values when the threads' depths differ). Each kernel's threads go to depths of their own, and
// each value is the CPU's: a sum 300 calls deep, Fibonacci (two calls), two functions that call each other, one
// that keeps eight numbers across its call, one that writes an array as it goes, and one with a call in a loop.
// Needs a GPU and its driver, so it is not part of the test suite (test/gpu/compile/recursive_stack.ts compiles
// one). It prints:
//
//   recursion deep: ok
//
//   tslang --emit=exe gpu_recursion_deep.ts -o gpu_recursion_deep.exe     (or tslang --emit=jit gpu_recursion_deep.ts)

function sumTo(n: int, scale: number): number {
    if (n <= 0) return 0;
    return n * scale + sumTo(n - 1, scale) * 0.999;
}

function fib(n: int): int {
    return n < 2 ? n : fib(n - 1) + fib(n - 2);
}

function isEven(n: int): boolean {
    return n == 0 ? true : isOdd(n - 1);
}

function isOdd(n: int): boolean {
    return n == 0 ? false : isEven(n - 1);
}

// eight numbers kept across the call: a frame of its own size
function wide(n: int, x: number): number {
    if (n <= 0) return x;
    const a = x + 1;
    const b = x * 2;
    const c = x - 3;
    const d = x * x;
    const e = a + b;
    const f = c * d;
    const g = e - f;
    const h = g * 0.5;
    const inner = wide(n - 1, x * 0.9);
    return (a + b + c + d + e + f + g + h) * 0.001 + inner;
}

// writes as it goes, returns nothing
function fill(out: number[], at: int, n: int, value: number) {
    if (n <= 0) return;
    out[at + n - 1] = value * n;
    fill(out, at, n - 1, value);
}

// a call in a loop: the sum of the partitions of n into parts of at most m, counted
function partitions(n: int, m: int): int {
    if (n == 0) return 1;
    let count = 0;
    for (let part = m < n ? m : n; part >= 1; part--) {
        count = count + partitions(n - part, part);
    }

    return count;
}

@kernel
function sums(i: int, out: number[]) {
    out[i] = sumTo((i * 37) % 300, 1.5);
}

@kernel
function fibs(i: int, out: int[]) {
    out[i] = fib(i % 18);
}

@kernel
function parities(i: int, out: int[]) {
    out[i] = isEven((i * 13) % 200) ? 1 : 0;
}

@kernel
function wides(i: int, out: number[]) {
    out[i] = wide(i % 120, i * 0.25);
}

@kernel
function fills(i: int, out: number[]) {
    fill(out, i * 50, (i * 7) % 51, i + 1);
}

@kernel
function counts(i: int, out: int[]) {
    out[i] = partitions(i % 20, i % 20);
}

function main() {
    const n = 512;
    let ok = true;

    const s: number[] = [];
    s.length = n;
    gpuLaunch(sums, n, s);
    for (let i = 0; i < n; i++) ok = ok && s[i] == sumTo((i * 37) % 300, 1.5);

    const f: int[] = [];
    f.length = n;
    gpuLaunch(fibs, n, f);
    for (let i = 0; i < n; i++) ok = ok && f[i] == fib(i % 18);

    const p: int[] = [];
    p.length = n;
    gpuLaunch(parities, n, p);
    for (let i = 0; i < n; i++) ok = ok && p[i] == (isEven((i * 13) % 200) ? 1 : 0);

    const w: number[] = [];
    w.length = n;
    gpuLaunch(wides, n, w);
    for (let i = 0; i < n; i++) ok = ok && Math.abs(w[i] - wide(i % 120, i * 0.25)) <= 1e-9 * Math.abs(w[i]) + 1e-12;

    const filled: number[] = [];
    filled.length = n * 50;
    for (let i = 0; i < n * 50; i++) filled[i] = -1;
    gpuLaunch(fills, n, filled);
    for (let i = 0; i < n; i++) {
        const count = (i * 7) % 51;
        for (let k = 0; k < 50; k++) {
            const want = k < count ? (i + 1) * (k + 1) : -1;
            ok = ok && filled[i * 50 + k] == want;
        }
    }

    const c: int[] = [];
    c.length = n;
    gpuLaunch(counts, n, c);
    for (let i = 0; i < n; i++) ok = ok && c[i] == partitions(i % 20, i % 20);

    print(ok ? "recursion deep: ok" : "recursion deep: WRONG");
}
