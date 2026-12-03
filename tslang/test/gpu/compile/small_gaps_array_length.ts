// A kernel makes arrays of a constant length only: one of a length known when it runs needs the CPU's heap
@kernel
function k(i: int, out: number[]) {
    const buf = new Array<number>(i + 1);
    buf[0] = i;
    out[i] = buf[0];
}

function main() {
    const out: number[] = [0];
    gpuLaunch(k, 1, out);
}
