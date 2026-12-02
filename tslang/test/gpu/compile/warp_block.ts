// a kernel that uses a warp's builtins has blocks of whole warps: 100 threads is not
@kernel({ block: 100 })
function k(i: int, a: number[]) {
    a[i] = gpuShuffleDown(a[i], 1);
}

function main() {
    const a: number[] = [1, 2, 3];
    gpuLaunch(k, 3, a);
}
