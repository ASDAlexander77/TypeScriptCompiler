// npuLaunch: x[2 * idx[i]] scales an index array's element, an f16 whose arithmetic rounds as f16 or not by the
// operands' types on the CPU: a gather reads x[idx[i]] only
@kernel
function evens(i: int, x: f16[], idx: f16[], out: f16[]) {
    out[i] = x[2 * idx[i]];
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    const idx: f16[] = [1, 0];
    const out: f16[] = [0, 0];
    npuLaunch(evens, 2, x, idx, out);
}
