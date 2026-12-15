@kernel
function smooth(i: int, x: f16[], out: f16[], n: int) {
    if (i > 0 && i < n - 1) {
        out[i] = (x[i - 1] + 2 * x[i] + x[i + 1]) * 0.25;
    } else {
        out[i] = x[i];
    }
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    const out: f16[] = [0, 0, 0, 0];
    npuLaunch(smooth, 4, x, out, 4);
}
