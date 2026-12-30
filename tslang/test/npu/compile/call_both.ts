// a function marked @gpu and @npu: a call of it says neither
@gpu
@npu
function twice(i: int, x: f16[]) {
    x[i] = x[i] * 2;
}

function main() {
    const x: f16[] = [1, 2, 3];
    twice(3, x);
}
