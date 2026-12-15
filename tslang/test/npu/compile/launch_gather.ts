// npuLaunch: strides (x[2 * i + 1], x[3 - i]) and a gather (x[idx[i]]): the runtime's copies, with their scales and
// offsets
@kernel
function picks(i: int, x: f16[], idx: f16[], out: f16[]) {
    out[i] = x[2 * i + 1] + x[3 - i] + x[idx[i]];
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    const idx: f16[] = [1, 2];
    const out: f16[] = [0, 0];
    npuLaunch(picks, 2, x, idx, out);
}
