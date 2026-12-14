// -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md R2, USER RULING): gpuBatch keeps on the GPU only the
// arrays made outside its function - `outside`, a const declared outside it (__tslang_gpu_keep) - and each launch
// copies the others in and back: `outsideLet` (a let may be given another array), `inside` (made in the function)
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
