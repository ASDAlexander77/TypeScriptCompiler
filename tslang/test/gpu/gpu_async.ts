// Launches that return while the GPU runs them (docs/gpu.md): a launch whose arrays all stay on the GPU (GpuArrays,
// arrays inside gpuBatch) does not wait for its kernel. Each launch here depends on the one before it, so any
// launch run out of order, or a read before the GPU finished, gives a wrong number. Then a launch that copies a
// plain array, gpuRead, gpuWrite and the end of a gpuBatch, each after launches still running. Needs a GPU and its
// driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe gpu_async.ts -o gpu_async.exe     (or tslang --emit=jit gpu_async.ts)
//   TSLANG_GPU_SYNC=1 waits after every launch, for comparison

@kernel
function addOne(i: int, src: number[], dst: number[]) {
    dst[i] = src[i] + 1;
}

@kernel
function addFrom(i: int, from: number[], to: number[]) {
    to[i] = to[i] + from[i];
}

function main() {
    const n = 4096;
    const host: number[] = [];
    for (let i = 0; i < n; i++) host.push(i);

    // a chain: a -> b -> a -> ..., 2000 launches, then one read
    const a = gpuArray(host);
    const b = gpuArray<number>(n);
    const steps = 1000;
    const t0 = Date.now();
    for (let s = 0; s < steps; s++) {
        gpuLaunch(addOne, n, a, b);
        gpuLaunch(addOne, n, b, a);
    }
    gpuRead(a, host);
    const ms = Date.now() - t0;
    let wrong = 0;
    for (let i = 0; i < n; i++) if (host[i] != i + 2 * steps) wrong++;
    print("chain wrong =", wrong, "(", 2 * steps, "launches in", ms, "ms )");
    assert(wrong == 0);

    // launches still running, then one that copies a plain array in and back: it sees their results
    for (let s = 0; s < 100; s++) gpuLaunch(addOne, n, a, b);
    const plain: number[] = [];
    for (let i = 0; i < n; i++) plain.push(0);
    gpuLaunch(addFrom, n, b, plain);
    wrong = 0;
    for (let i = 0; i < n; i++) if (plain[i] != i + 2 * steps + 1) wrong++;
    print("plain after running ones wrong =", wrong);
    assert(wrong == 0);

    // gpuWrite after launches still running: they finish with the old values first
    for (let i = 0; i < n; i++) host[i] = -i;
    gpuLaunch(addOne, n, a, b);
    gpuWrite(a, host);
    gpuLaunch(addOne, n, a, b);
    gpuRead(b, host);
    assert(host[5] == -4 && host[n - 1] == -(n - 1) + 1);

    // the end of a gpuBatch, after its launches (on arrays it keeps) are still running
    const kept: number[] = [];
    for (let i = 0; i < n; i++) kept.push(i);
    gpuBatch(() => {
        for (let s = 0; s < 50; s++) gpuLaunch(addFrom, n, b, kept);
    });
    // b is -i + 1 for each i: kept = i + 50 * (-i + 1)
    wrong = 0;
    for (let i = 0; i < n; i++) if (kept[i] != i + 50 * (-i + 1)) wrong++;
    print("batch end wrong =", wrong);
    assert(wrong == 0);

    gpuFree(a);
    gpuFree(b);
    print("async: ok");
}
