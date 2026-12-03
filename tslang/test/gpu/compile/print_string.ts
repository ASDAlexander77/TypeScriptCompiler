// print in a kernel prints numbers, booleans and literal text: a string made in the kernel (a template string) is the CPU's
@kernel
function k(i: int, a: number[]) {
    print(`thread ${i}`);
}

function main() {
    const a: number[] = [1];
    gpuLaunch(k, 1, a);
}
