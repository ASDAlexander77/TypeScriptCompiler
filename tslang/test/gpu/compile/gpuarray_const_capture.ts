// a const bound, inside an arrow or a nested function, to a GpuArray that function captures, then launched on
@kernel
function twice(i: int, j: int, xs: float[]) {
    xs[i] = xs[i] * 2;
}

function main() {
    const n = 64;
    const host: float[] = [];
    host.length = n;
    const a = gpuArray(host);
    gpuBatch(() => {
        const b = a;
        gpuLaunch(twice, [n, 1], b);
    });
    function again() {
        const c = a;
        gpuLaunch(twice, [n, 1], c);
    }
    again();
}
