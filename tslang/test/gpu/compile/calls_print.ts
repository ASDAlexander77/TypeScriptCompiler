@kernel
function k(i: int, a: int[]) {
    print(a[i]);
}

function main() {
    const a: int[] = [1, 2, 3];
    gpuLaunch(k, 3, a);
}
