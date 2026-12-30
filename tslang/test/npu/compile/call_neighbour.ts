// an @npu function has npuLaunch's limits: an element at an index made of an f16 is an error
@npu
function squares(i: int, x: f16[], out: f16[]) {
    out[i] = x[i + x[i]];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    squares(3, x, out);
}
