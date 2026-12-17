// gpuWrite of a part: from a place on, from a place in the other array, and how many
@kernel
function half(i: int, a: number[]) {
    a[i] = a[i] * 0.5;
}

function write(d: GpuArray<number>, a: number[], at: number, n: int) {
    gpuWrite(d, a, at);
    gpuWrite(d, a, 8, 2);
    gpuWrite(d, a, at, n, 4);
}

function main() {
    const d = gpuArray<number>(16);
    const a: number[] = [1, 2, 3, 4, 5, 6, 7, 8];
    write(d, a, 0, 1);
    gpuLaunch(half, 16, d);
    gpuFree(d);
}
