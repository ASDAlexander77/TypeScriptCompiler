// npuLaunch: an int chosen by ?: on an array's value, then multiplied
@kernel
function k(i: int, x: f16[], w: int) {
    let p: int = x[i] > 1 ? 1001 : 3;
    p = p * 3 + 1;
    x[i] = x[i] + p;
}

function main() {
    const x: f16[] = [1, 2, 3];
    let w = 2;
    w = 3;
    npuLaunch(k, 3, x, w);
}
