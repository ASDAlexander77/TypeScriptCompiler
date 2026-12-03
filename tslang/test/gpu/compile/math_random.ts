// Math.random in a kernel: the entry takes a seed after its arguments (kind -3, the run time fills it each launch),
// and the calls, here through a helper too, become the GPU's own generator. A kernel of no arguments for gpuReduce;
// gpuSeed, the runtime's __tslang_gpu_seed.
// The default library's declaration of Math.random: the test compiles with --no-default-lib
declare namespace Math {
    function random(): number;
}

function scaled(x: number): number {
    return x * Math.random();
}

@kernel
function k(i: int, x: number[], y: number[]) {
    y[i] = scaled(x[i]) + Math.random();
}

@kernel
function hits(i: int): int {
    return Math.random() < 0.5 ? 1 : 0;
}

function main() {
    const x: number[] = [1.5, -2.5];
    const y: number[] = [0, 0];
    gpuSeed(42);
    gpuLaunch(k, 2, x, y);
    print(gpuReduce(hits, 2));
}
