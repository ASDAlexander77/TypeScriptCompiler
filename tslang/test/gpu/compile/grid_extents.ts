// a grid has 2 or 3 extents
@kernel
function k(x: int, y: int, a: int[]) {
    a[x] = y;
}

function main() {
    const a: int[] = [0];
    gpuLaunch(k, [1, 1, 1, 1], a);
}
