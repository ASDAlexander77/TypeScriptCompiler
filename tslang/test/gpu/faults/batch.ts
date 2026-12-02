// inside gpuBatch: reported at the batch's end, where its arrays are copied back
@kernel
function k(i: int, a: number[]) {
    a[i + 2] = i;
}

function main() {
    const a: number[] = [0, 0, 0, 0];
    print("before");
    gpuBatch(() => {
        gpuLaunch(k, 4, a);
    });
    print("after");
}
