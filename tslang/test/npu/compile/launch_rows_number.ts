// npuLaunch: a number[] index of two steps: a fraction could round otherwise, an error
@kernel
function k(i: int, x: f16[], idx: number[], out: f16[], s: int) {
    out[i] = x[(idx[i] + 1) * 4];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: number[] = [1, 0, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, idx, out, 2);
}
