// a kernel that waits at gpuBarrier reads an array in a loop: the array's data pointer is read once, before the loop
// (#2539: it was read again for each element, `ld.global.b64` right before the element's load)
@kernel({ block: 64 })
function sums(i: int, y: float[], x: float[]) {
    const parts = gpuShared<float>(64);
    let sum: float = 0;
    for (let j = 0; j < 64; j++) sum += x[i * 64 + j];
    parts[gpuThreadIndex()] = sum;
    gpuBarrier();
    y[i] = parts[63 - gpuThreadIndex()];
}

function main() {
    const y: float[] = [1], x: float[] = [1];
    gpuLaunch(sums, 1, y, x);
}
