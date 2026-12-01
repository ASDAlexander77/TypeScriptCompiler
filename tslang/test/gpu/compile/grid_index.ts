// a kernel launched on a 2D grid takes its x and y first, as ints
@kernel
function k(x: int, a: number[]) {
    a[x] = 1;
}

function main() {
    const a: number[] = [0];
    gpuLaunch(k, [1, 1], a);
}
