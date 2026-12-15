// npuLaunch: an int[] index array's element as a value (the NPU computes in f16): an index only, x[idx[i]]
@kernel
function plus(i: int, x: f16[], idx: int[]) {
    x[i] = x[i] + idx[i];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [2, 1, 0];
    npuLaunch(plus, 3, x, idx);
}
