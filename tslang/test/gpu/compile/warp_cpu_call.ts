// a warp is a GPU's: a kernel that uses its builtins, called on the CPU, is an error
@kernel
function k(i: int, a: int[]) {
    a[i] = gpuBallot(a[i] > 0);
}

function main() {
    const a: int[] = [1, 2, 3];
    k(0, a);
}
