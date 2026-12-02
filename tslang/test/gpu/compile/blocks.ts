// A kernel's own block (docs/gpu.md): a 16 x 16 tile of a grid, a block of 128, and gpuThreadIndex(1) and the
// like, and an @gpu one. Compiled for every GPU (test/gpu/CMakeLists.txt): Intel's SPIR-V of them is valid
@kernel({ block: [16, 16] })
function transpose(x: int, y: int, w: int, h: int, a: number[], t: number[]) {
    const tile = gpuShared<number>(256);
    tile[gpuThreadIndex(1) * 16 + gpuThreadIndex(0)] = a[y * w + x];
    gpuBarrier();
    t[x * h + y] = tile[gpuThreadIndex(1) * 16 + gpuThreadIndex(0)] + gpuBlockSize(1) * 0;
}

@kernel({ block: 128 })
function scale(i: int, a: number[]) {
    a[i] = a[i] * gpuBlockSize();
}

@gpu({ block: 64 })
function twice(i: int, a: number[]) {
    a[i] = a[i] * 2;
}

function main() {
    const a: number[] = [1, 2, 3, 4, 5, 6];
    const t: number[] = [0, 0, 0, 0, 0, 0];
    gpuLaunch(transpose, [3, 2], 3, 2, a, t);
    gpuLaunch(scale, 6, a);
    twice(6, a);
    print(t[0], a[0]);
}
