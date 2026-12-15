// npuLaunch: an int parameter given a fraction drops it, as a call on the CPU does: in an index and as a value
@kernel
function k(i: int, x: f16[], out: f16[], s: int) {
    out[i] = x[i * s] * s;
}

function main() {
    const x: f16[] = [1, 2, 3, 4, 5, 6];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 2, x, out, 2.5);
}
