// Shared memory and barriers (docs/gpu.md): each block adds up its 256 values in an array it shares, halving it
// step by step with a barrier between the steps, and a tiled matrix product; both checked against plain loops on
// the CPU. Barrier mistakes show only now and then, so each runs many times. Needs a GPU and its driver, so it is
// not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these).
//
//   tslang --emit=exe gpu_shared.ts -o gpu_shared.exe     (or tslang --emit=jit gpu_shared.ts)

// a block's sum: sums[block] = a[i] for the block's i < n, added up
@kernel
function blockSums(i: int, a: number[], sums: number[], n: int) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    // every thread of the block runs, the last block's past n too: those add 0
    tile[t] = i < n ? a[i] : 0;
    gpuBarrier();
    for (let s = gpuBlockSize() >> 1; s > 0; s = s >> 1) {
        if (t < s) {
            tile[t] = tile[t] + tile[t + s];
        }
        gpuBarrier();
    }

    if (t == 0) {
        sums[gpuBlockIndex()] = tile[0];
    }
}

// c = a * b for size x size matrices (row by row), each block a 16 x 16 tile of c, the rows of a and columns of
// b it needs read 16 x 16 at a time into shared memory
@kernel
function matrixProduct(i: int, a: float[], b: float[], c: float[], size: int) {
    const tileA = gpuShared<float>(256);
    const tileB = gpuShared<float>(256);
    const t = gpuThreadIndex();
    const tx = t % 16;
    const ty = (t - tx) / 16;
    const tilesAcross = size / 16;
    const block = gpuBlockIndex();
    const blockColumn = block % tilesAcross;
    const row = ((block - blockColumn) / tilesAcross) * 16 + ty;
    const column = blockColumn * 16 + tx;
    let sum: float = 0;
    for (let k = 0; k < size; k = k + 16) {
        tileA[t] = a[row * size + k + tx];
        tileB[t] = b[(k + ty) * size + column];
        gpuBarrier();
        for (let m = 0; m < 16; m++) {
            const p: float = tileA[ty * 16 + m] * tileB[m * 16 + tx];
            sum = sum + p;
        }
        gpuBarrier();
    }

    c[row * size + column] = sum;
}

function checkSums(n: int, runs: int) {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push((i * 7) % 100);
    const blocks = n == 0 ? 1 : (n + 255) / 256 - ((n + 255) % 256) / 256;
    const want: number[] = [];
    for (let b = 0; b < blocks; b++) {
        let s: number = 0;
        for (let i = b * 256; i < b * 256 + 256 && i < n; i++) s += a[i];
        want.push(s);
    }

    let bad = 0;
    for (let run = 0; run < runs; run++) {
        const sums: number[] = [];
        for (let b = 0; b < blocks; b++) sums.push(-1);
        gpuLaunch(blockSums, n, a, sums, n);
        for (let b = 0; b < blocks; b++) {
            const expected = n == 0 ? -1 : want[b];
            if (sums[b] != expected) bad++;
        }
    }

    print("block sums n =", n, "blocks =", blocks, "runs =", runs, "wrong =", bad);
    assert(bad == 0);
}

function checkProduct(size: int, runs: int) {
    const a: float[] = [];
    const b: float[] = [];
    for (let i = 0; i < size * size; i++) {
        a.push((i % 13) - 6);
        b.push((i % 7) - 3);
    }

    const want: float[] = [];
    for (let r = 0; r < size; r++) {
        for (let col = 0; col < size; col++) {
            let s: float = 0;
            for (let k = 0; k < size; k++) {
                const p: float = a[r * size + k] * b[k * size + col];
                s = s + p;
            }
            want.push(s);
        }
    }

    let bad = 0;
    for (let run = 0; run < runs; run++) {
        const c: float[] = [];
        for (let i = 0; i < size * size; i++) c.push(0);
        gpuLaunch(matrixProduct, size * size, a, b, c, size);
        for (let i = 0; i < size * size; i++) if (c[i] != want[i]) bad++;
    }

    print("matrix product", size, "x", size, "runs =", runs, "wrong =", bad);
    assert(bad == 0);
}

function main() {
    checkSums(1000003, 50);
    checkSums(100, 50);
    checkSums(256, 50);
    checkSums(0, 1);
    checkProduct(128, 20);
    print("shared: ok");
}
