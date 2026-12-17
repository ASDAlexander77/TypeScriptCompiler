// gpuWrite's places are numbers
@kernel
function half(i: int, a: number[]) {
    a[i] = a[i] * 0.5;
}

const a: number[] = [1, 2];
const d = gpuArray<number>(4);
gpuLaunch(half, 4, d);
gpuWrite(d, a, 0, "1");
