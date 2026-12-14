// -mm=rc: gpu_batch_views.ts without the collector, a dropped array freed at once (its address free for the next): the
// batch holds a reference to each array it keeps (GpuRuntime.c, __tslang_gpu_hold) until it ends.
//
//   tslang --emit=exe -mm=rc gpu_batch_views_rc.ts -o gpu_batch_views_rc.exe

// Typed arrays inside gpuBatch (docs/gpu.md): each launch's view is a header of its own, and the batch keeps the
// typed array on the GPU by its elements. The same typed array (or a new subarray of the same elements) is copied
// in once; subarrays of one buffer that do not overlap are two arrays on the GPU; one that overlaps another the GPU
// holds sends that one back first, so it sees what the kernels wrote. TSLANG_GPU_PROFILE=1 shows the copies (none
// after a typed array's first launch). Needs a GPU and its driver, so it is not part of the test suite.
//
//   tslang --emit=exe gpu_batch_views.ts -o gpu_batch_views.exe     (or tslang --emit=jit gpu_batch_views.ts)

@kernel
function saxpy(i: int, x: Float32Array, y: Float32Array, a: float) {
    y[i] = a * x[i] + y[i];
}

@kernel
function add(i: int, a: Float64Array, v: number) {
    a[i] = a[i] + v;
}

// a typed array into an ordinary array
@kernel
function sumInto(i: int, from: Int32Array, to: int[]) {
    to[i] = to[i] + from[i];
}

function main() {
    // the same typed arrays in each launch
    const n = 10000;
    const x = new Float32Array(n);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) { x[i] = i; y[i] = 0; }
    gpuBatch(() => {
        for (let k = 0; k < 100; k++) gpuLaunch(saxpy, n, x, y, 1);
    });
    let wrong = 0;
    for (let i = 0; i < n; i++) if (y[i] != 100 * i) wrong++;
    print("same arrays: y[3] =", y[3], "wrong =", wrong);
    assert(wrong == 0);

    // subarrays of one buffer that do not overlap, a new subarray each launch: two arrays on the GPU
    const big = new Float64Array(300);
    gpuBatch(() => {
        for (let k = 0; k < 10; k++) {
            gpuLaunch(add, 100, big.subarray(0, 100), 1);
            gpuLaunch(add, 100, big.subarray(100, 200), 2);
        }
    });
    wrong = 0;
    for (let i = 0; i < 300; i++) if (big[i] != (i < 100 ? 10 : i < 200 ? 20 : 0)) wrong++;
    print("apart: big[0] =", big[0], "big[150] =", big[150], "big[250] =", big[250], "wrong =", wrong);
    assert(wrong == 0);

    // subarrays that overlap: the second sees what the kernels wrote to the first, and back again
    const over = new Float64Array(200);
    gpuBatch(() => {
        for (let k = 0; k < 5; k++) gpuLaunch(add, 100, over.subarray(0, 100), 1);
        for (let k = 0; k < 5; k++) gpuLaunch(add, 100, over.subarray(50, 150), 10);
        gpuLaunch(add, 100, over.subarray(0, 100), 100);
    });
    wrong = 0;
    for (let i = 0; i < 200; i++) {
        const expected = (i < 100 ? 5 + 100 : 0) + (i >= 50 && i < 150 ? 50 : 0);
        if (over[i] != expected) wrong++;
    }
    print("overlap: over[10] =", over[10], "over[60] =", over[60], "over[120] =", over[120], "wrong =", wrong);
    assert(wrong == 0);

    // a typed array made for each step and dropped, the collector run between the steps, beside an ordinary array
    const total: int[] = [];
    for (let i = 0; i < 64; i++) total.push(0);
    gpuBatch(() => {
        for (let k = 0; k < 50; k++) {
            const step = new Int32Array(64);
            for (let i = 0; i < 64; i++) step[i] = k;
            gpuLaunch(sumInto, 64, step, total);
            for (let g = 0; g < 20; g++) { const junk = new Int32Array(64); junk[0] = g; }
        }
    });
    wrong = 0;
    for (let i = 0; i < 64; i++) if (total[i] != 49 * 50 / 2) wrong++;
    print("temporaries: total[0] =", total[0], "wrong =", wrong);
    assert(wrong == 0);

    // an empty one, in a batch
    gpuBatch(() => {
        gpuLaunch(add, 0, new Float64Array(0), 1);
    });

    print("batch views: ok");
}
