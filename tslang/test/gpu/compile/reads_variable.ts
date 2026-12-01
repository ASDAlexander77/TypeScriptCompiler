const scale: int[] = [1, 2, 3];

@kernel
function k(i: int, a: int[]) {
    a[i] = a[i] * scale[i];
}

function main() {
    const a: int[] = [1, 2, 3];
    gpuLaunch(k, 3, a);
}
