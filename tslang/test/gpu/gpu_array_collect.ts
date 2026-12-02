// GpuArray's length, gpuRead(d) giving a new array, and GpuArrays the program no longer holds (docs/gpu.md): their
// GPU memory is given back when the collector finds them gone, so a loop that never calls gpuFree does not run out
// of it. The loop makes 64 arrays of 512 MB, more than a GPU holds; GpuArrays the program does hold (in an object,
// in an array) keep theirs through the collections it brings. Needs a GPU and its driver, so it is not part of the
// test suite (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe gpu_array_collect.ts -o gpu_array_collect.exe     (or tslang --emit=jit gpu_array_collect.ts)
//   TSLANG_GPU_PROFILE=1 says when GPU memory is given back

@kernel
function scale(i: int, a: number[], by: number) {
    a[i] = a[i] * by;
}

@kernel
function fill(i: int, a: float[]) {
    a[i] = i;
}

class Holder {
    constructor(public data: GpuArray<number>) {}
}

function main() {
    const host: number[] = [];
    for (let i = 0; i < 1000; i++) host.push(i);

    // length, and gpuRead into a new array
    const d = gpuArray(host);
    assert(d.length == 1000);
    gpuLaunch(scale, d.length, d, 3);
    const back = gpuRead(d);
    assert(back.length == 1000 && back[0] == 0 && back[999] == 2997);
    print("length", d.length, "read", back[1], back[999]);

    // kept: in an object and in an array
    const holder = new Holder(gpuArray(host));
    const kept: GpuArray<number>[] = [gpuArray(host), gpuArray(host)];

    // forgotten: 64 x 512 MB, never freed by the program
    const big = 64 * 1024 * 1024;
    let sum: number = 0;
    for (let round = 0; round < 64; round++) {
        const tmp = gpuArray<float>(big);
        gpuLaunch(fill, tmp.length, tmp);
        // CPU garbage too, so the collector also runs on its own
        const junk: number[] = [];
        for (let j = 0; j < 10000; j++) junk.push(j);
        sum += junk.length;
    }
    print("made 64 x 512 MB, sum", sum);

    gpuLaunch(scale, holder.data.length, holder.data, 2);
    gpuLaunch(scale, kept[1].length, kept[1], 5);
    const a = gpuRead(holder.data);
    const b = gpuRead(kept[1]);
    const c = gpuRead(kept[0]);
    assert(a[10] == 20 && b[10] == 50 && c[10] == 10);
    print("kept:", a[10], b[10], c[10]);

    gpuFree(d);
    print("collect: ok");
}
