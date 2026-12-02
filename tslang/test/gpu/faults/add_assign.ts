// `+=` past the end (a read and a write)
@kernel
function k(i: int, a: int[]) {
    a[i * 2] += 1;
}

function main() {
    const a: int[] = [];
    for (let i = 0; i < 100; i++) a.push(0);
    print("before");
    gpuLaunch(k, 100, a);
    print("after");
}
