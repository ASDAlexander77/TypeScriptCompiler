// npuLaunch: an int[] read at another element than i (start[i + 1]), a value the CPU computes, and an index of it
@kernel
function ends(i: int, x: f16[], start: int[], out: f16[]) {
    out[i] = x[start[i + 1]] + start[i + 1] - start[i];
}

function main() {
    const x: f16[] = [1, 2, 3];
    const start: int[] = [0, 1, 1, 2];
    const out: f16[] = [0, 0, 0];
    npuLaunch(ends, 3, x, start, out);
}
