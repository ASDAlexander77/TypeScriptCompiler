// npuLaunch: a local made of an int[] index array's element, used as a value: an index only (x[j])
@kernel
function plus(i: int, x: f16[], idx: int[], out: f16[]) {
    const j = idx[i];
    out[i] = x[j] + j;
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [2, 1, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(plus, 3, x, idx, out);
}
