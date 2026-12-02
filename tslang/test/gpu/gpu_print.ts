// print in a kernel (docs/gpu.md): the GPU records each print, and after the kernel the CPU prints them as print
// does there, to the digit; a helper the kernel calls prints so too, a barrier kernel's threads past n print
// nothing, and gpuReduce's and a grid's kernels print. Needs a GPU and its driver, so it is not part of the test
// suite (test/gpu/CMakeLists.txt compiles kernels on these). It prints, each kernel from one thread:
//
//   k 2 3.5 0.30000001192092896 true -0 NaN
//   helper 7 [ 1, 2 ]
//   shared 100 100
//   reduce 5
//   grid 1 2
//   print: ok
//
//   tslang --emit=exe gpu_print.ts -o gpu_print.exe     (or tslang --emit=jit gpu_print.ts)

function helper(x: number) {
    print("helper", x, [1, 2]);
}

@kernel
function k(i: int, a: number[], f: float[]) {
    if (i == 2) {
        print("k", i, a[i], f[i], i > 1, -0 * a[i], a[i] - a[i] + NaN);
        helper(a[i] * 2);
    }
}

@kernel
function shared(i: int, a: number[]) {
    const tile = gpuShared<number>(256);
    tile[gpuThreadIndex()] = a[i];
    gpuBarrier();
    // threads 300 to 511 run too (their blocks are whole), and print nothing
    if (i % 100 == 0 && i > 0) {
        print("shared", i, tile[gpuThreadIndex()]);
    }
}

@kernel
function sum(i: int, a: number[]): number {
    if (i == 5) {
        print("reduce", a[i]);
    }
    return a[i];
}

@kernel
function grid(x: int, y: int, a: number[]) {
    if (x == 1 && y == 2) {
        print("grid", x, y);
    }
}

function main() {
    const a: number[] = [0, 1, 3.5, 3];
    const f: float[] = [0.1, 0.2, 0.3, 0.4];
    gpuLaunch(k, 4, a, f);

    const b: number[] = [];
    for (let i = 0; i < 150; i++) {
        b.push(i);
    }
    gpuLaunch(shared, 150, b);
    const total = gpuReduce(sum, 150, b);
    gpuLaunch(grid, [4, 4], b);
    print(total == 11175 ? "print: ok" : "print: wrong total " + total);
}
