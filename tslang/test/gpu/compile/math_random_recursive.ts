// Math.random through a function that calls itself: refused, as its calls are inlined into the kernel's entry
declare namespace Math {
    function random(): number;
}

function walk(n: int): number {
    return n <= 0 ? Math.random() : walk(n - 1);
}

@kernel
function k(i: int, y: number[]) {
    y[i] = walk(i);
}

function main() {
    const y: number[] = [0, 0];
    gpuLaunch(k, 2, y);
}
