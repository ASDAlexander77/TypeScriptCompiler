// a plain store past the end, by the last five threads
@kernel
function k(i: int, a: number[]) {
    a[i + 5] = i;
}

function main() {
    const a: number[] = [];
    for (let i = 0; i < 1000; i++) a.push(0);
    print("before");
    gpuLaunch(k, 1000, a);
    print("after");
}
