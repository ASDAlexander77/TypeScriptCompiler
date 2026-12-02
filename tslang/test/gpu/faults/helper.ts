// a write past the end in a function the kernel calls (not a kernel itself: its write would grow the array on the
// CPU)
function put(a: number[], at: int, v: number) {
    a[at] = v;
}

@kernel
function k(i: int, a: number[]) {
    put(a, i + 1, i);
}

function main() {
    const a: number[] = [0, 0, 0, 0];
    print("before");
    gpuLaunch(k, 4, a);
    print("after");
}
