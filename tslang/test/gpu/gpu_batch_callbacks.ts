// gpuFilter, gpuFold and gpuSort with a compare inside gpuBatch (docs/gpu.md, "Callbacks"): each reads arrays on
// the CPU after its launches (how many the filter kept, the folded value, the sorted order), so those come back from
// the batch's GPU first. Before, the batch still held them: the filter stopped with "an array the GPU holds in
// gpuBatch was resized by the CPU", gpuFold gave 0 and gpuSort left the array as it was. A filter alone, a chain
// with one, two filters and a launch after them on the same source, gpuFold, and gpuSort after a launch that wrote
// the array on the GPU. Needs a GPU and its driver, so it is not part of the test suite
// (test/gpu/compile/batch_filter.ts compiles a filter in a batch). It prints:
//
//   batch callbacks: ok
//
//   tslang --emit=exe gpu_batch_callbacks.ts -o gpu_batch_callbacks.exe     (or tslang --emit=jit gpu_batch_callbacks.ts)

function main() {
    const n = 1000;
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i);

    let ok = true;
    let s: number[] = [];
    gpuBatch(() => {
        s = gpuFilter(a, (y) => y > 10);
    });
    ok = ok && s.length == 989 && s[0] == 11 && s[988] == 999;

    let f: number[] = [];
    gpuBatch(() => {
        f = gpuFilter(gpuMap(a, (x) => x * 2), (y) => y % 3 == 0);
    });
    ok = ok && f.length == 334 && f[1] == 6 && f[333] == 1998;

    const out: number[] = [];
    out.length = n;
    let low: number[] = [];
    let high: number[] = [];
    gpuBatch(() => {
        low = gpuFilter(a, (y) => y < 5);
        high = gpuFilter(a, (y) => y >= 995);
        gpuLaunch((i: int) => {
            out[i] = a[i] + 1;
        }, n);
    });
    ok = ok && low.length == 5 && low[4] == 4 && high.length == 5 && high[4] == 999 && out[999] == 1000;

    // an empty result, and one that keeps every element
    let none: number[] = [];
    let all: number[] = [];
    gpuBatch(() => {
        none = gpuFilter(a, (y) => y < 0);
        all = gpuFilter(a, (y) => y >= 0);
    });
    ok = ok && none.length == 0 && all.length == n && all[n - 1] == n - 1;

    // gpuFold's value, read on the CPU
    let total: number = 0;
    gpuBatch(() => {
        total = gpuFold((i: int) => a[i], n, (x, y) => x + y);
    });
    ok = ok && total == 499500;

    // gpuSort with a compare, of an array a launch of the batch wrote on the GPU just before, and a launch after it
    // that reads the sorted elements
    const b: number[] = [];
    for (let i = 0; i < n; i++) b.push(0);
    const after: number[] = [];
    after.length = n;
    gpuBatch(() => {
        gpuLaunch((i: int) => {
            b[i] = (i * 7919) % n;
        }, n);
        gpuSort(b, (x, y) => y - x);
        gpuLaunch((i: int) => {
            after[i] = b[i] * 2;
        }, n);
    });
    let descending = true;
    for (let i = 1; i < n; i++) if (b[i - 1] < b[i]) descending = false;
    ok = ok && descending && b[0] == n - 1 && b[n - 1] == 0 && after[0] == 2 * (n - 1);

    print(ok ? "batch callbacks: ok" : "batch callbacks: WRONG");
}
