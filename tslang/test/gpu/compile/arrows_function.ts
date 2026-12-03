// An arrow kernel that calls a function of the function it is in: refused (the GPU runs the program's functions)
function main() {
    const twice = (x: number) => x * 2;
    const a: number[] = [1, 2];
    gpuLaunch((i: int) => {
        a[i] = twice(a[i]);
    }, 2);
}
