// The program's variable read through a function that calls itself: refused, as its calls are inlined into the
// kernel's entry
let step = 2;

function walk(n: int): number {
    return n <= 0 ? step : walk(n - 1);
}

@kernel
function k(i: int, y: number[]) {
    y[i] = walk(i);
}

function main() {
    const y: number[] = [0, 0];
    gpuLaunch(k, 2, y);
}
