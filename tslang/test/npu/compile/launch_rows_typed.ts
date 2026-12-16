// npuLaunch: an index local declared an int, made of a number[]'s element: it drops the fraction, on the CPU
@kernel
function k(i: int, x: f16[], idx: number[], out: f16[], s: int) {
    const j: int = idx[i];
    out[i] = x[j * 4];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: number[] = [1, 0, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, idx, out, 2);
}
