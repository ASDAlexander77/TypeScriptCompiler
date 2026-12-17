// npuWrite of a part: from a place on, from a place in the other array, and how many
function write(d: NpuArray, a: f16[], at: number, n: int) {
    npuWrite(d, a, at);
    npuWrite(d, a, 8, 2);
    npuWrite(d, a, at, n, 4);
}

function main() {
    const d = npuArray(16);
    const a: f16[] = [1, 2, 3, 4, 5, 6, 7, 8];
    write(d, a, 0, 1);
    npuFree(d);
}
