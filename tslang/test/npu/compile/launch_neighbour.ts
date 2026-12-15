// npuLaunch: a kernel reading another element than its own is not element-wise
@kernel
function smooth(i: int, x: f16[], out: f16[]) {
    out[i] = x[i] + x[i + 1];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(smooth, 2, x, out);
}
