// npuLaunch: an int made of an int parameter: made on the CPU, one number the graph is given
@kernel
function k(i: int, x: f16[], w: int) {
    let p = w;
    p = p * 3;
    x[i] = x[i] + p;
}

function main() {
    const x: f16[] = [1, 2, 3];
    let w = 2;
    w = 3;
    npuLaunch(k, 3, x, w);
}
