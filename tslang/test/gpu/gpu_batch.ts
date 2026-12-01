// gpuBatch (docs/gpu.md): arrays stay on the GPU between the launches inside it, and come back when it ends,
// also when an exception leaves it. Checked against the same kernels run on the CPU. Not in ctest: CI has no GPU.
@kernel
function step(i: int, pos: number[], vel: number[]) {
    pos[i] = pos[i] + vel[i] * 0.01;
}

@kernel
function scale(i: int, pos: number[], factor: number) {
    pos[i] = pos[i] * factor;
}

function main() {
    const n = 200000;
    const pos: number[] = []; const vel: number[] = []; const cpu: number[] = [];
    for (let i = 0; i < n; i++) { pos.push(i); vel.push(i % 7); cpu.push(i); }

    // many launches, two kernels, a nested batch: the arrays come back once, at the outer end
    gpuBatch(() => {
        for (let s = 0; s < 50; s++) gpuLaunch(step, n, pos, vel);
        gpuBatch(() => {
            gpuLaunch(scale, n, pos, 0.5);
        });
        gpuLaunch(step, n, pos, vel);
    });
    for (let s = 0; s < 50; s++) for (let i = 0; i < n; i++) step(i, cpu, vel);
    for (let i = 0; i < n; i++) scale(i, cpu, 0.5);
    for (let i = 0; i < n; i++) step(i, cpu, vel);

    // an exception out of the batch still ends it: what the kernel wrote is back, and the launch after it is an
    // ordinary one again (it sees the CPU's change)
    let caught = false;
    try {
        gpuBatch(() => {
            gpuLaunch(scale, n, pos, 2);
            throw "stop";
        });
    } catch (e) {
        caught = true;
    }
    for (let i = 0; i < n; i++) scale(i, cpu, 2);
    pos[0] = 1000; cpu[0] = 1000;
    gpuLaunch(scale, n, pos, 3);
    for (let i = 0; i < n; i++) scale(i, cpu, 3);

    let mismatches = 0;
    for (let i = 0; i < n; i++) if (pos[i] != cpu[i]) mismatches++;
    print("caught =", caught, "pos[0] =", pos[0], "mismatches =", mismatches);
    assert(caught && mismatches == 0);
}
