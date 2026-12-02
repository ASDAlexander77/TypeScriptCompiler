// print in a kernel prints numbers, booleans and literal text: a string made in the kernel is the CPU's
@kernel
function k(i: int, a: number[]) {
    print(i > 0 ? "yes" : "no");
}

function main() {
    const a: number[] = [1];
    gpuLaunch(k, 1, a);
}
