// npuLaunch: a loop of 65 passes, more than it unrolls (64)
@kernel
function many(i: int, x: f16[]) {
    for (let k = 0; k < 65; k++) {
        x[i] = x[i] * 0.5;
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    npuLaunch(many, 3, x);
}
