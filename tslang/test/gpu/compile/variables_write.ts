// A kernel that writes the program's variable: refused (the GPU's write would not reach the program)
let total = 0;

@kernel
function k(i: int, a: number[]) {
    total = a[i];
}

function main() {
    const a: number[] = [1, 2];
    gpuLaunch(k, 2, a);
}
