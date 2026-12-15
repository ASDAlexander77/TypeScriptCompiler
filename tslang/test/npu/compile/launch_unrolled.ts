// npuLaunch: a loop with bounds known when compiling, unrolled: x[i] squared three times, then x[i + k] for k = 1, 2
@kernel
function powers(i: int, x: f16[], out: f16[]) {
    let v = x[i];
    for (let k = 0; k < 3; k++) {
        v = v * v;
    }
    for (let k = 1; k <= 2; k++) {
        v += x[i + k];
    }
    out[i] = v;
}

function main() {
    const x: f16[] = [1, 2, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(powers, 3, x, out);
}
