// npuLaunch: a loop bounded by a parameter the launch gives a constant: unrolled for it, 2 passes and 3
@kernel
function powers(i: int, x: f16[], n: int) {
    for (let k = 0; k < n; k++) {
        x[i] = x[i] * (k + 5);
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    const passes = 3;
    npuLaunch(powers, 3, x, 2);
    npuLaunch(powers, 3, x, passes);
}
