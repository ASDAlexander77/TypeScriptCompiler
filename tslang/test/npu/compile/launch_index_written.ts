// npuLaunch: a kernel reading x[idx[i]] and writing idx: an index array is read before any element is written
@kernel
function chase(i: int, x: f16[], idx: f16[]) {
    idx[i] = x[idx[i]];
}

function main() {
    const x: f16[] = [1, 2, 3, 4];
    const idx: f16[] = [1, 0];
    npuLaunch(chase, 2, x, idx);
}
