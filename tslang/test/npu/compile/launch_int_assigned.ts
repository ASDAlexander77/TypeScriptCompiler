// npuLaunch: an int assigned again, times the index: one value the CPU computes
@kernel
function k(i: int, x: f16[], out: f16[]) {
    let p = 2;
    p += 1;
    out[i] = i * p;
}

function main() {
    const x: f16[] = [1, 2.5, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, out);
}
