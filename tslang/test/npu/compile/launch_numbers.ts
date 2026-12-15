// npuLaunch: the NPU computes in f16, so a kernel's arrays are f16[] or Float16Array
@kernel
function twice(i: int, x: number[]) {
    x[i] = x[i] * 2;
}

function main() {
    const x: number[] = [1, 2, 3];
    npuLaunch(twice, 3, x);
}
