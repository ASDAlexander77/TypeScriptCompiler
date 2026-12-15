// npuLaunch: a gather by an int[] and by an f16[] through a local (const j = idx[i]; x[j])
@kernel
function both(i: int, x: f16[], idx: int[], half: f16[], out: f16[]) {
    const j = idx[i];
    const h = half[i];
    out[i] = x[j] + x[h];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [2, 1, 0];
    const half: f16[] = [0, 1, 2];
    const out: f16[] = [0, 0, 0];
    npuLaunch(both, 3, x, idx, half, out);
}
