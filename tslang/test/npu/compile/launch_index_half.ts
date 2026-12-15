// npuLaunch: an index made with an f16 parameter, which rounds it: computed on the CPU
@kernel
function k(i: int, x: f16[], idx: int[], out: f16[], s: f16) {
    out[i] = x[i * s];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [1, 0, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, idx, out, 2);
}
