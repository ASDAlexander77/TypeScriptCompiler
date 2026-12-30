// @npu functions called from a kernel are plain calls there, and no group
@npu
function twice(i: int, x: f16[]) {
    x[i] = x[i] * 2;
}

@kernel
function twiceBoth(i: int, a: f16[], b: f16[]) {
    twice(i, a);
    twice(i, b);
}

function main() {
    const a: f16[] = [1, 2, 3];
    const b: f16[] = [4, 5, 6];
    twiceBoth(0, a, b);
}
