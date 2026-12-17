// gpuWrite takes at most a place, another and a count
@kernel
function half(i: int, a: number[]) {
    a[i] = a[i] * 0.5;
}

const a: number[] = [1, 2];
const d = gpuArray<number>(4);
gpuLaunch(half, 4, d);
gpuWrite(d, a, 0, 0, 1, 1);
