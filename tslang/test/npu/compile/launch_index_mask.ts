// npuLaunch: an int[] index of "none" (-1) guarding its read: masks the runtime makes of the index's values
@kernel
function lookup(i: int, x: f16[], idx: int[], out: f16[]) {
    const j = idx[i];
    out[i] = j >= 0 ? x[j] : -1;
}

function main() {
    const x: f16[] = [1, 2, 3];
    const idx: int[] = [2, -1, 0];
    const out: f16[] = [0, 0, 0];
    npuLaunch(lookup, 3, x, idx, out);
}
