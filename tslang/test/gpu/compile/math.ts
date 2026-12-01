@kernel
function k(i: int, x: number[], y: number[]) {
    const v = x[i];
    y[i] = Math.sqrt(Math.abs(v)) + Math.floor(v) + Math.ceil(v) + Math.trunc(v) + Math.round(v) + Math.sign(v) + Math.fround(v);
}

function main() {
    const x: number[] = [1.5, -2.5];
    const y: number[] = [0, 0];
    gpuLaunch(k, 2, x, y);
}
