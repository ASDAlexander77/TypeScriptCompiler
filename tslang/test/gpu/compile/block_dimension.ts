// gpuThreadIndex(d) takes 0, 1 or 2 (docs/gpu.md)
@kernel({ block: [8, 8] })
function k(x: int, y: int, a: number[]) {
    a[x] = gpuThreadIndex(3);
}

function main() {
    const a: number[] = [0];
    gpuLaunch(k, [1, 1], a);
}
