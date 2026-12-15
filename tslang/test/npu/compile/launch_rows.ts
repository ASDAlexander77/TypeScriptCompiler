// npuLaunch: an int[] index scaled and offset, folded into one scale and offset: (idx[i] + 1) * 4 - 2
@kernel
function k(i: int, x: f16[], idx: int[], out: f16[], s: int) {
    const row = (idx[i] + 1) * 4;
    out[i] = x[row - 2] + x[5 - idx[i]];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [1, 0, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, idx, out, 2);
}
