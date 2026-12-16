// npuLaunch: an int an if on an array's value changed, then multiplied: both of its two made on the CPU, the graph chooses
@kernel
function k(i: int, x: f16[], w: int) {
    let p = w;
    if (x[i] > 1) {
        p = p * 3;
    } else {
        p = 5;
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
