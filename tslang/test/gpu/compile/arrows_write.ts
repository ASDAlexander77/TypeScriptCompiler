// An arrow kernel that writes a variable it captured: refused (the GPU's write would not reach it)
function main() {
    let total = 0;
    const a: number[] = [1, 2];
    gpuLaunch((i: int) => {
        total += a[i];
    }, 2);
}
