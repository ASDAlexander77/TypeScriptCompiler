// npuLaunch: an int whose text doubles with each pass, too long for the CPU to make: an error, not f16 steps
@kernel
function k(i: int, x: f16[], w: int) {
    let p = w;
    for (let k = 0; k < 14; k++) {
        p = p * p;
    }
    x[i] = x[i] + p;
}

function main() {
    const x: f16[] = [1, 2, 3];
    let w = 2;
    w = 1;
    npuLaunch(k, 3, x, w);
}
