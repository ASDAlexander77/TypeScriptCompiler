// -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md R2 as revised, USER RULING): gpuBatch keeps on the GPU
// each array its launches give it (__tslang_gpu_keep), `outside`, `outsideLet` and `inside` alike, and own's free of a
// block in this module first tells the runtime (__tslang_gpu_freeing), which forgets an array the batch has
@kernel
function inc(i: int, xs: number[]) {
    xs[i] = xs[i] + 1;
}

function main() {
    const n: int = 1 << 20;
    const outside: number[] = [];
    let outsideLet: number[] = [];
    for (let i = 0; i < n; i++) { outside.push(i); outsideLet.push(i); }
    gpuBatch(() => {
        const inside: number[] = [];
        for (let i = 0; i < n; i++) inside.push(i);
        for (let k = 0; k < 3; k++) {
            gpuLaunch(inc, n, outside);
            gpuLaunch(inc, n, outsideLet);
            gpuLaunch(inc, n, inside);
        }
        print("inside", inside[5]);
    });
    print("outside", outside[5], outsideLet[5]);
}
