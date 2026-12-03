// a function of numbers that calls itself, called deeper than its stack on the GPU goes (its frames in 16 KB)
function deep(n: int, x: number): number {
    return n <= 0 ? x : deep(n - 1, x + 1) * 0.5;
}

@kernel
function k(i: int, a: number[]) {
    a[i] = deep(i * 100000, 1);
}

function main() {
    const a: number[] = [0, 0, 0, 0];
    print("before");
    gpuLaunch(k, 4, a);
    print("after");
}
