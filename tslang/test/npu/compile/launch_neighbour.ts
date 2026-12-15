// npuLaunch: a kernel reading x[i + x[i]] reads neither x[i + k], x[a * i + b] nor x[idx[i]]: another element than the
// NPU can be given
@kernel
function squares(i: int, x: f16[], out: f16[]) {
    out[i] = x[i + x[i]];
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    const out: f16[] = [0, 0];
    npuLaunch(squares, 2, x, out);
}
