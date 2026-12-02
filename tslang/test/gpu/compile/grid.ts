// a kernel on a 3D grid: gpuLaunch(kernel, [w, h, d], ...) runs kernel(x, y, z, ...), its own entry (__gpu_place_3d)
@kernel
function place(x: int, y: int, z: int, volume: int[], w: int, h: int) {
    volume[(z * h + y) * w + x] = x * 10000 + y * 100 + z;
}

// and on a 2D one, b only read: it is not copied back (0x10000), a is
@kernel
function scale(x: int, y: int, a: float[], b: float[], w: int) {
    a[y * w + x] = b[y * w + x] * 2;
}

function main() {
    const volume: int[] = [0, 0, 0, 0, 0, 0, 0, 0];
    gpuLaunch(place, [2, 2, 2], volume, 2, 2);
    const a: float[] = [0, 0, 0, 0];
    const b: float[] = [1, 2, 3, 4];
    gpuLaunch(scale, [2, 2], a, b, 2);
}
