// npuLaunch: an int of a parameter and a loop's variable (w + k): an input for each pass
@kernel
function k(i: int, x: f16[], w: int) {
    let s: f16 = 0;
    for (let k = 0; k < 5; k++) {
        s += x[i] * (w + k);
    }
    x[i] = s;
}

function main() {
    const x: f16[] = [1, 2, 3];
    let w = 2;
    w = 3;
    npuLaunch(k, 3, x, w);
}
