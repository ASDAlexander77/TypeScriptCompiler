// npuLaunch: a gather's index offset through a local (x[j + 1]): a gather reads x[idx[i]] only
@kernel
function next(i: int, x: f16[], idx: f16[], out: f16[]) {
    const j = idx[i];
    out[i] = x[j + 1];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: f16[] = [1, 0, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(next, 3, x, idx, out);
}
