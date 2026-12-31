// npuLaunch: an int local made of the index is given a fraction (the CPU drops it): an error
@kernel
function k(i: int, x: f16[], out: f16[]) {
    let p: int = i;
    p = p + x[i];
    out[i] = p;
}

function main() {
    const x: f16[] = [1, 2.5, 3];
    const out: f16[] = [0, 0, 0];
    npuLaunch(k, 3, x, out);
}
