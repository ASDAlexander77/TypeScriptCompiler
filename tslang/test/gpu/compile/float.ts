@kernel
function k(i: int, a: float[], s: float) {
    const v: float = a[i];
    a[i] = v * s;
}

function main() {
    const a: float[] = [1, 2, 3];
    const s: float = 2;
    gpuLaunch(k, 3, a, s);
}
