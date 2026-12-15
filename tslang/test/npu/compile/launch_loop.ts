// npuLaunch: a loop is not element-wise
@kernel
function powers(i: int, x: f16[]) {
    for (let k = 0; k < 3; k++) {
        x[i] = x[i] * x[i];
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(powers, 3, x);
}
