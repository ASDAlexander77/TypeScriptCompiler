// npuLaunch: a loop whose body changes its bound: its passes are counted before the first, an error
@kernel
function k(i: int, x: f16[], n: int) {
    let m = n;
    for (let k = 0; k < m && k < 4; k++) {
        m -= 1;
        x[i] = x[i] + 1;
    }
}

function main() {
    const x: f16[] = [1, 2, 3];
    let n = 2;
    n = 4;
    npuLaunch(k, 3, x, n);
}
