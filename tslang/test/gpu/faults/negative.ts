// an index below 0 is past the end too
@kernel
function k(i: int, a: number[]) {
    a[i - 1] = i;
}

function main() {
    const a: number[] = [0, 0, 0];
    print("before");
    gpuLaunch(k, 3, a);
    print("after");
}
