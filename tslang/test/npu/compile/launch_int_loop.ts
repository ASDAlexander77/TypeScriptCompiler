// npuLaunch: an int a loop bounded at run time changes: exact in each pass (3, 9), and the last that runs chosen
@kernel
function k(i: int, x: f16[], w: int) {
    let p = 1;
    for (let k = 0; k < w && k < 2; k++) {
        p = p * 3;
    }
    x[i] = x[i] + p;
}

function main() {
    const x: f16[] = [1, 2, 3];
    let w = 2;
    w = 3;
    npuLaunch(k, 3, x, w);
}
