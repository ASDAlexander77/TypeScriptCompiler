// npuLaunch: an int an if on a parameter changed: the CPU knows which, so one number
@kernel
function k(i: int, x: f16[], w: int) {
    let p = w;
    if (w > 2) {
        p = p * 3;
    }
    p = p * 7;
    x[i] = x[i] + p;
}

function main() {
    const x: f16[] = [1, 2, 3];
    let w = 2;
    w = 3;
    npuLaunch(k, 3, x, w);
}
