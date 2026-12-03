// gpuLocal<T>(n): an array of the thread's own, on its stack (allocas of the kernel, on the GPU and on the CPU); and
// a class object that may be null as an argument
class Particle {
    x: number = 1;
}

@kernel
function k(i: int, p: Particle | null, values: number[]) {
    const own = gpuLocal<number>(8);
    for (let j = 0; j < 8; j++) {
        own[j] = values[i * 8 + j];
    }
    values[i] = (p ? p.x : 0) + own[7];
}

function main() {
    const values: number[] = [1, 2, 3, 4, 5, 6, 7, 8];
    gpuLaunch(k, 1, new Particle(), values);
    gpuLaunch(k, 1, null, values);
}
