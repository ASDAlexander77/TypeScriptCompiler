// a read past the end (a neighbour's element, at the last index): it gives 0 and is reported, as a write is
@kernel
function k(i: int, a: number[], b: number[]) {
    b[i] = a[i] + a[i + 1];
}

function main() {
    const a: number[] = [1, 2, 3, 4];
    const b: number[] = [0, 0, 0, 0];
    print("before");
    gpuLaunch(k, 4, a, b);
    print("after");
}
