@kernel
function inc(i: int, a: int[]) {
    a[i] = a[i] + 1;
}

function main() {
    const a: int[] = [1, 2, 3];
    gpuBatch(() => {
        gpuLaunch(inc, 3, a);
        gpuLaunch(inc, 3, a);
    });
}
