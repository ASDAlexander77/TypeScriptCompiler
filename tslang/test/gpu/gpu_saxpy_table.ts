// gpuLaunch with a kernel that loops over a table passed as an argument (a program variable the kernel
// read directly would be refused: the GPU does not share it). Not in ctest: CI has no GPU.
// NVIDIA: run as is. AMD: build with TSLANG_GPU_ARCH=<gfx...> (and ld.lld reachable, see tslang/gpu.cpp).
@kernel
function saxpy(i: int, x: number[], scale: number[], y: number[]) {
    let acc = 0.0;
    for (let k = 0; k < 4; k++) {
        acc += x[i] * scale[k];
    }
    y[i] = acc + y[i];
}

function main() {
    const n = 1000;
    const scale: number[] = [1, 2, 3, 4];
    const x: number[] = []; const y: number[] = []; const cpu: number[] = [];
    for (let i = 0; i < n; i++) { x.push(i); y.push(1); cpu.push(1); }
    gpuLaunch(saxpy, n, x, scale, y);
    for (let i = 0; i < n; i++) saxpy(i, x, scale, cpu);
    let mismatches = 0;
    for (let i = 0; i < n; i++) if (y[i] != cpu[i]) mismatches++;
    print("y[1] =", y[1], "y[n-1] =", y[n - 1], "mismatches =", mismatches);
    assert(mismatches == 0);
}
