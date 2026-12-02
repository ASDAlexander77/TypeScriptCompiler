// a block of more than 1024 threads is an error (docs/gpu.md)
@kernel({ block: [64, 32] })
function k(x: int, y: int, a: number[]) {
    a[x] = y;
}

function main() {
    const a: number[] = [0];
    gpuLaunch(k, [1, 1], a);
}
