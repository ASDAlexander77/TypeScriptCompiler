// npuLaunch: a scaled index local compared (a value) and read by (a gather)
@kernel
function k(i: int, x: f16[], idx: int[], out: f16[], s: int) {
    const j = idx[i] * 4;
    out[i] = j < 2 ? x[j] : 0;
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [1, 0, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, idx, out, 2);
}
