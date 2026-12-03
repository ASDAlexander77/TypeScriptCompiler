// An arrow kernel with an argument of its own of no type: refused (only the index is an int)
function main() {
    const a: number[] = [1, 2];
    gpuLaunch((i, b) => {
        a[i] = b[i];
    }, 2, a);
}
