// a kernel that returns nothing has nothing to add up
@kernel
function k(i: int, a: number[]) {
    a[i] = 0;
}

function main() {
    const a: number[] = [1];
    gpuReduce(k, 1, a);
}
