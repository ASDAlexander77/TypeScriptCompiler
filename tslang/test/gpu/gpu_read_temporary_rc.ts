// gpuRead(d) makes an array that is read at once, with no name: under -mm=rc the array is the caller's from the
// start (born with none, the read's call gave back the only reference it had and `[3]` read freed memory; with a
// big array, given back to the system, that faulted).
@kernel
function fill(i: int, a: number[], v: number) {
    a[i] = v + i;
}

function third(n: int): number {
    const d = gpuArray<number>(n);
    gpuLaunch(fill, n, d, 1);
    return gpuRead(d)[3];
}

function main() {
    let s: number = 0;
    for (let k = 0; k < 3; k++) s += third(1024);
    // 128 MB each: a freed block this big is the system's again
    for (let k = 0; k < 3; k++) s += third(16 * 1024 * 1024);
    print("sum", s);
}
