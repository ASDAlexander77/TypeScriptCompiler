// npuLaunch: calls inlined: square(x[i]) twice (once a parameter named i, the helper's own), a helper calling another
function square(i: f16) {
    return i * i;
}

function quad(v: f16) {
    const s = square(v);
    return square(s);
}

@kernel
function powers(i: int, x: f16[], out: f16[]) {
    out[i] = quad(x[i]) + square(x[i]);
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(powers, 3, x, out);
}
