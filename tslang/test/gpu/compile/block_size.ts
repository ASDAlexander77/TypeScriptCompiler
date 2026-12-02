// a block of more than 1024 threads is an error (docs/gpu.md); the kernel comes after the launch, so it is the
// compiler's last step (tslang/gpu.cpp) that says it
function main() {
    const a: number[] = [0];
    gpuLaunch(k, [1, 1], a);
}

@kernel({ block: [64, 32] })
function k(x: int, y: int, a: number[]) {
    a[x] = y;
}
