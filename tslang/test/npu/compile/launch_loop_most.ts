// npuLaunch: a loop bounded by a parameter and by its most passes: 2 made, the CPU counting those that run
@kernel
function powers(i: int, x: f16[], n: int) {
    for (let k = 0; k < n && k < 2; k++) {
        x[i] = x[i] * (k + 5);
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    let n = 2;
    n = 1;
    npuLaunch(powers, 3, x, n);
}
