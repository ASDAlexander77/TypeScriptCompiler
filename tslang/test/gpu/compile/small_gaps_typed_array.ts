// A kernel cannot make a typed array (the default library's, on the CPU's heap): an array of a constant length can be
@kernel
function k(i: int, out: number[]) {
    const f = new Float32Array(8);
    f[0] = i;
    out[i] = f[0];
}

function main() {
    const out: number[] = [0];
    gpuLaunch(k, 1, out);
}
