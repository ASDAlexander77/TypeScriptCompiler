// GpuArray (docs/gpu.md): made, launched with (gpuLaunch, a grid, gpuReduce, an @gpu call, in gpuBatch), read (into
// an array, and into a new one), its length, written and freed. Compiled only (test/gpu/CMakeLists.txt): each
// becomes a call of the runtime's.

@kernel
function step(i: int, src: number[], dst: number[]) {
    dst[i] = src[i] * 0.5 + i;
}

// an int sum: a sum of numbers needs 64-bit atomics, which Intel's SPIR-V checked here has not
@kernel
function square(i: int, a: int[]): int {
    return a[i] * a[i];
}

@kernel
function fill(x: int, y: int, w: int, out: number[]) {
    out[y * w + x] = x + y;
}

@gpu
function addTo(i: int, from: number[], to: number[]) {
    to[i] = to[i] + from[i];
}

function main() {
    const a: number[] = [1, 2, 3, 4];
    const d = gpuArray(a);
    const e = gpuArray<number>(4);
    gpuLaunch(step, 4, d, e);
    gpuLaunch(step, 4, e, a);
    const ints = gpuArray<int>(4);
    print(gpuReduce(square, 4, ints));
    gpuFree(ints);
    gpuLaunch(fill, [2, 2], 2, e);
    gpuBatch(() => {
        addTo(4, a, d);
        addTo(4, d, e);
    });
    gpuRead(e, a);
    const all = gpuRead(e);
    print(all.length, e.length);
    gpuWrite(d, a);
    gpuFree(d);
    gpuFree(e);
    print(a[0]);
}
