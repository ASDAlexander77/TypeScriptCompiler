// npuLaunch: a step of 0.5 for `let k = 0`, an int on the CPU, which would drop the fraction
@kernel
function halves(i: int, x: f16[]) {
    for (let k = 0; k < 2; k += 0.5) {
        x[i] = x[i] + k;
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(halves, 3, x);
}
