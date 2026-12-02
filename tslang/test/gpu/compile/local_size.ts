// a thread's own array is of 16 KB at most
@kernel
function k(i: int, values: number[]) {
    const own = gpuLocal<number>(4096);
    values[i] = own[0];
}

function main() {
    const values: number[] = [1];
    gpuLaunch(k, 1, values);
}
