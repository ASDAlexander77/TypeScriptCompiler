// A kernel's own block (docs/gpu.md): `@kernel({ block: 128 })`, and blocks of 2 and 3 dimensions that tile a grid,
// `@kernel({ block: [16, 16] })` on gpuLaunch(kernel, [w, h], ...). Checked against the CPU: a block sum in blocks
// of 128, a tiled matrix product of sizes that are not multiples of 16, a 3D block, gpuBlockSize() in a function
// two kernels of different blocks share. Needs a GPU and its driver, so it is not part of the test suite
// (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe gpu_blocks.ts -o gpu_blocks.exe     (or tslang --emit=jit gpu_blocks.ts)

// each block of 128 adds up its values
@kernel({ block: 128 })
function blockSums128(i: int, a: number[], sums: number[], sizes: int[]) {
    const tile = gpuShared<number>(128);
    const t = gpuThreadIndex();
    tile[t] = a[i];
    gpuBarrier();
    for (let s = gpuBlockSize() >> 1; s > 0; s = s >> 1) {
        if (t < s) tile[t] = tile[t] + tile[t + s];
        gpuBarrier();
    }
    if (t == 0) {
        sums[gpuBlockIndex()] = tile[0];
        sizes[gpuBlockIndex()] = gpuBlockSize();
    }
}

// C (m x p) = A (m x k) * B (k x p), a 16 x 16 tile of C per block, A's and B's tiles in shared memory
@kernel({ block: [16, 16] })
function matmul(col: int, row: int, a: number[], b: number[], c: number[], m: int, k: int, p: int) {
    const tileA = gpuShared<number>(256);
    const tileB = gpuShared<number>(256);
    const tx = gpuThreadIndex(0);
    const ty = gpuThreadIndex(1);
    let sum: number = 0;
    for (let base = 0; base < k; base += 16) {
        tileA[ty * 16 + tx] = row < m && base + tx < k ? a[row * k + base + tx] : 0;
        tileB[ty * 16 + tx] = base + ty < k && col < p ? b[(base + ty) * p + col] : 0;
        gpuBarrier();
        for (let j = 0; j < 16; j++) sum += tileA[ty * 16 + j] * tileB[j * 16 + tx];
        gpuBarrier();
    }
    // the threads past the grid's edge (col >= p, row >= m) write nothing
    c[row * p + col] = sum;
}

// a 4 x 4 x 4 block: each point, and its place in its block
@kernel({ block: [4, 4, 4] })
function cube(x: int, y: int, z: int, w: int, h: int, out: number[], places: int[]) {
    const i = (z * h + y) * w + x;
    out[i] = x + 100 * y + 10000 * z;
    places[i] = gpuThreadIndex(0) + 10 * gpuThreadIndex(1) + 100 * gpuThreadIndex(2) + 1000 * gpuBlockSize(2);
}

// gpuBlockSize() in a function two kernels of different blocks call: each sees its own
function blockSize(): int {
    return gpuBlockSize();
}

@kernel({ block: 64 })
function sizes64(i: int, out: int[]) {
    out[i] = blockSize();
}

@kernel({ block: 512 })
function sizes512(i: int, out: int[]) {
    out[i] = blockSize() + gpuBlockIndex() * 0;
}

// a block of one dimension on a grid: flat, as blocks of 256 are
@kernel({ block: 64 })
function flatGrid(x: int, y: int, w: int, out: number[], blocks: int[]) {
    out[y * w + x] = x * y;
    blocks[y * w + x] = gpuBlockIndex();
}

function main() {
    const n = 1000;   // 8 blocks of 128, the last with 24 threads past n
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i);
    const sums: number[] = [];
    const sizes: int[] = [];
    for (let b = 0; b < 8; b++) { sums.push(0); sizes.push(0); }
    gpuLaunch(blockSums128, n, a, sums, sizes);
    let wrong = 0;
    for (let b = 0; b < 8; b++) {
        let expected: number = 0;
        for (let i = b * 128; i < Math.min(n, (b + 1) * 128); i++) expected += i;
        if (sums[b] != expected || sizes[b] != 128) wrong++;
    }
    print("blocks of 128: sums[7] =", sums[7], "wrong =", wrong);
    assert(wrong == 0);

    const m = 70;
    const k = 50;
    const p = 90;
    const ma: number[] = [];
    const mb: number[] = [];
    const mc: number[] = [];
    for (let i = 0; i < m * k; i++) ma.push((i % 7) - 3);
    for (let i = 0; i < k * p; i++) mb.push((i % 5) - 2);
    for (let i = 0; i < m * p; i++) mc.push(-7);
    gpuLaunch(matmul, [p, m], ma, mb, mc, m, k, p);
    wrong = 0;
    for (let r = 0; r < m; r++)
        for (let c = 0; c < p; c++) {
            let s: number = 0;
            for (let j = 0; j < k; j++) s += ma[r * k + j] * mb[j * p + c];
            if (mc[r * p + c] != s) wrong++;
        }
    print("tiled matmul", m, "x", p, ": c[0] =", mc[0], "c[last] =", mc[m * p - 1], "wrong =", wrong);
    assert(wrong == 0);

    const w = 10;
    const h = 9;
    const d = 7;
    const out: number[] = [];
    const places: int[] = [];
    for (let i = 0; i < w * h * d; i++) { out.push(-1); places.push(-1); }
    gpuLaunch(cube, [w, h, d], w, h, out, places);
    wrong = 0;
    for (let z = 0; z < d; z++)
        for (let y = 0; y < h; y++)
            for (let x = 0; x < w; x++) {
                const i = (z * h + y) * w + x;
                if (out[i] != x + 100 * y + 10000 * z) wrong++;
                if (places[i] != (x % 4) + 10 * (y % 4) + 100 * (z % 4) + 4000) wrong++;
            }
    print("3D block: places[last] =", places[w * h * d - 1], "wrong =", wrong);
    assert(wrong == 0);

    const s64: int[] = [];
    const s512: int[] = [];
    for (let i = 0; i < 1000; i++) { s64.push(0); s512.push(0); }
    gpuLaunch(sizes64, 1000, s64);
    gpuLaunch(sizes512, 1000, s512);
    wrong = 0;
    for (let i = 0; i < 1000; i++) if (s64[i] != 64 || s512[i] != 512) wrong++;
    print("shared helper: 64 and 512, wrong =", wrong);
    assert(wrong == 0);

    const gw = 30;
    const gh = 20;
    const flat: number[] = [];
    const blocks: int[] = [];
    for (let i = 0; i < gw * gh; i++) { flat.push(-1); blocks.push(-1); }
    gpuLaunch(flatGrid, [gw, gh], gw, flat, blocks);
    wrong = 0;
    for (let y = 0; y < gh; y++)
        for (let x = 0; x < gw; x++) {
            if (flat[y * gw + x] != x * y) wrong++;
            if (blocks[y * gw + x] != Math.floor((y * gw + x) / 64)) wrong++;
        }
    print("flat grid in blocks of 64: wrong =", wrong);
    assert(wrong == 0);

    print("blocks: ok");
}
