// -mm=rc: gpu_batch_temporaries.ts without the collector, a dropped array freed at once (its address free for the next): the
// batch holds a reference to each array it keeps (GpuRuntime.c, __tslang_gpu_hold) until it ends.
//
//   tslang --emit=exe -mm=rc gpu_batch_temporaries_rc.ts -o gpu_batch_temporaries_rc.exe

// gpuBatch keeps every array a launch gives the GPU alive until the batch ends (docs/gpu.md), a temporary too:
// here a new array per step, most of them dropped at once, and the collector run between the steps. Before, a
// dropped one could be collected and its address given to the next, which the batch then took for the old one
// ("resized by the CPU", or the end of the batch copying into freed memory). Needs a GPU and its driver.
//
//   tslang --emit=exe gpu_batch_temporaries.ts -o gpu_batch_temporaries.exe     (or tslang --emit=jit ...)

@kernel
function fill(i: int, t: number[], v: number) { t[i] = v; }

function main() {
    const kept: number[][] = [];
    gpuBatch(() => {
        for (let k = 0; k < 200; k++) {
            const t: number[] = [0, 0, 0, 0];
            gpuLaunch(fill, 4, t, k);
            if (k % 2 == 0) kept.push(t);
            for (let g = 0; g < 50; g++) { const junk: number[] = [g, g, g]; }
        }
    });
    let bad = 0;
    for (let j = 0; j < kept.length; j++) if (kept[j][0] != j * 2 || kept[j][3] != j * 2) bad++;
    print("kept", kept.length, "bad", bad);
    assert(bad == 0);
    print("batch temporaries: ok");
}
