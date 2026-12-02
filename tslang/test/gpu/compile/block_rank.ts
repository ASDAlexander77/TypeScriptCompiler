// a block of 2 dimensions tiles a grid of 2: a launch of n threads is an error (docs/gpu.md)
@kernel({ block: [16, 16] })
function k(x: int, y: int, a: number[]) {
    a[x] = y;
}

@kernel
function flat(i: int, a: number[]) {
    a[i] = i;
}

function main() {
    const a: number[] = [0];
    gpuLaunch(flat, 1, a);
    gpuLaunch(k, 1, 0, a);
}
