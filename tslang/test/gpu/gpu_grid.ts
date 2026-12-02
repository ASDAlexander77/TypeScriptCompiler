// 2D and 3D launches (docs/gpu.md): gpuLaunch(kernel, [w, h], ...) runs kernel(x, y, ...) for every x < w, y < h,
// and [w, h, d] kernel(x, y, z, ...). Checked against the same kernels called on the CPU in loops. Needs a GPU and
// its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on grids).
//
//   tslang --emit=exe gpu_grid.ts -o gpu_grid.exe     (or tslang --emit=jit gpu_grid.ts)

// a 3 x 3 box blur of a w x h image (row by row), the edges taking what neighbours they have
@kernel
function blur(x: int, y: int, image: float[], out: float[], w: int, h: int) {
    let sum: float = 0;
    let count = 0;
    for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            const ny = y + dy;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                sum = sum + image[ny * w + nx];
                count++;
            }
        }
    }
    const average: float = sum / count;
    out[y * w + x] = average;
}

// each cell of a w x h x d volume says where it is
@kernel
function place(x: int, y: int, z: int, volume: int[], w: int, h: int) {
    volume[(z * h + y) * w + x] = x * 10000 + y * 100 + z;
}

function main() {
    // 1000 x 37: 37000 threads, not a multiple of the block's 256
    const w = 1000;
    const h = 37;
    const image: float[] = [];
    const out: float[] = [];
    const cpu: float[] = [];
    for (let i = 0; i < w * h; i++) {
        image.push((i * 37) % 255);
        out.push(-1);
        cpu.push(-1);
    }

    gpuLaunch(blur, [w, h], image, out, w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) blur(x, y, image, cpu, w, h);
    let blurWrong = 0;
    for (let i = 0; i < w * h; i++) if (out[i] != cpu[i]) blurWrong++;
    print("blur", w, "x", h, "wrong =", blurWrong, "corner", out[0], "middle", out[18 * w + 500]);
    assert(blurWrong == 0);

    // 17 x 13 x 11
    const vw = 17;
    const vh = 13;
    const vd = 11;
    const volume: int[] = [];
    for (let i = 0; i < vw * vh * vd; i++) volume.push(-1);
    gpuLaunch(place, [vw, vh, vd], volume, vw, vh);
    let placeWrong = 0;
    for (let z = 0; z < vd; z++)
        for (let y = 0; y < vh; y++)
            for (let x = 0; x < vw; x++)
                if (volume[(z * vh + y) * vw + x] != x * 10000 + y * 100 + z) placeWrong++;
    print("volume", vw, "x", vh, "x", vd, "wrong =", placeWrong);
    assert(placeWrong == 0);

    // an extent of 0, or below: nothing runs
    const untouched: int[] = [-1, -1];
    gpuLaunch(place, [0, 5, 5], untouched, 1, 1);
    gpuLaunch(place, [-2, -3, 1], untouched, 1, 1);
    assert(untouched[0] == -1 && untouched[1] == -1, "no launch for an empty grid");

    print("grid: ok");
}
