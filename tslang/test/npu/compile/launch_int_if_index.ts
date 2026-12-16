// npuLaunch: an int an if gives a value, times the index: i * 3 or i * 2, each made on the CPU
@kernel
function k(i: int, x: f16[], out: f16[]) {
    let p = 2;
    if (x[i] > 2) {
        p = 3;
    }
    out[i] = i * p;
}

function main() {
    const x: f16[] = [1, 2.5, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, out);
}
