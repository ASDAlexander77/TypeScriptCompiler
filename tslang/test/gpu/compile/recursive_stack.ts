// functions of numbers that call themselves, each made a loop over a stack of its own for every GPU (tslang/gpu.cpp's
// stackKernelRecursion): one call, two (Fibonacci), two functions that call each other, one that writes an array, and
// one with its call in a loop (test/gpu/gpu_recursion_deep.ts runs them)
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

function fill(out: number[], at: int, n: int, value: number) {
    if (n <= 0) return;
    out[at + n - 1] = value * n;
    fill(out, at, n - 1, value);
}

function partitions(n: int, m: int): int {
    if (n == 0) return 1;
    let count = 0;
    for (let part = m < n ? m : n; part >= 1; part--) {
        count = count + partitions(n - part, part);
    }

    return count;
}

@kernel
function k(i: int, out: number[], ints: int[]) {
    out[i] = sumTo(i % 300, 1.5) + (isEven(i % 200) ? 1 : 0);
    ints[i] = fib(i % 18) + partitions(i % 20, i % 20);
    fill(out, i * 50, i % 51, i + 1);
}

export function run(out: number[], ints: int[]) {
    gpuLaunch(k, 512, out, ints);
}
