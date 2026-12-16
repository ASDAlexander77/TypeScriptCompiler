// npuLaunch: an int[] read at an index made of an array's f16: not one the CPU can compute before the graph, an error
@kernel
function chase(i: int, x: f16[], idx: int[], out: f16[]) {
    out[i] = idx[x[i]];
}

function main() {
    const x: f16[] = [1, 2, 0];
    const idx: int[] = [2, 1, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(chase, 3, x, idx, out);
}
