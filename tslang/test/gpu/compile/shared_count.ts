// the count of gpuShared is laid out when the kernel is compiled: a variable is refused
@kernel
function k(i: int, a: number[], n: int) {
    const tile = gpuShared<number>(n);
    tile[0] = a[i];
}

function main() {
    const a: number[] = [1];
    gpuLaunch(k, 1, a, 1);
}
