// a shuffle's value is a number of 4 or 8 bytes
@kernel
function k(i: int, a: boolean[]) {
    a[i] = gpuShuffle(a[i], 0);
}

function main() {
    const a: boolean[] = [true];
    gpuLaunch(k, 1, a);
}
