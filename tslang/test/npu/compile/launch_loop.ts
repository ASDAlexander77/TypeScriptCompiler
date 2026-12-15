// npuLaunch: a loop whose bound is a number of the call (n), not one known when compiling: not unrolled
@kernel
function powers(i: int, x: f16[], n: int) {
    for (let k = 0; k < n; k++) {
        x[i] = x[i] * x[i];
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(powers, 3, x, 3);
}
