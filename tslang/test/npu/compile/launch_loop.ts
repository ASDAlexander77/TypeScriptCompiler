// npuLaunch: a loop whose bound is known only when the program runs (a let the launch gives): it says no most passes
@kernel
function powers(i: int, x: f16[], n: int) {
    for (let k = 0; k < n; k++) {
        x[i] = x[i] * x[i];
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    let n = 2;
    n = 3;
    npuLaunch(powers, 3, x, n);
}
