// npuLaunch: gathers through locals, by an int[], by an f16[] and by a number[] (the runtime's own for an int[] and a
// number[], exact past 2048)
@kernel
function both(i: int, x: f16[], idx: int[], half: f16[], at: number[], out: f16[]) {
    const j = idx[i];
    const h = half[i];
    out[i] = x[j] + x[h] + x[at[i]];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [2, 1, 0];
    const half: f16[] = [0, 1, 2];
    const at: number[] = [1, 1, 1];
    const out: f16[] = [0, 0, 0];
    npuLaunch(both, 3, x, idx, half, at, out);
}
