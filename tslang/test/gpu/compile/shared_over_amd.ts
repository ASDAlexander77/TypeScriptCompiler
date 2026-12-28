// Two shared arrays of 40 KB: each under the 48 KB a kernel's array may be, together over AMD's 64 KB, which its
// backend alone reports
@kernel
function both(i: int, a: float[]) {
    const first = gpuShared<float>(10000);
    const second = gpuShared<float>(10000);
    const t = gpuThreadIndex();
    first[t] = a[i];
    second[t] = a[i];
    gpuBarrier();
    a[i] = first[t] + second[t];
}

function main() {
    const a: float[] = [1, 2, 3];
    gpuLaunch(both, 3, a);
}
