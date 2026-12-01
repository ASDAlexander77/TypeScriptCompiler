// Compiled (not run) by ctest for each GPU tslang has a backend for: test/gpu/CMakeLists.txt
@kernel
function add(i: int, a: int[], b: int[], c: int[]) {
    c[i] = a[i] + b[i];
}

function main() {
    const a: int[] = [1, 2, 3];
    const b: int[] = [10, 20, 30];
    const c: int[] = [0, 0, 0];
    gpuLaunch(add, 3, a, b, c);
}
