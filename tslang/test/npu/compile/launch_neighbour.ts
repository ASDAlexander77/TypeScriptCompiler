// npuLaunch: a kernel reading x[i * i] reads neither x[i + k], x[a * i + b] nor x[a * idx[i] + b]: another element
// than the NPU can be given
@kernel
function squares(i: int, x: f16[], out: f16[]) {
    out[i] = x[i * i];
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    const out: f16[] = [0, 0];
    npuLaunch(squares, 2, x, out);
}
