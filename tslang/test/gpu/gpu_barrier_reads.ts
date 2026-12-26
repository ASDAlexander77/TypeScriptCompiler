// Reads of a kernel that waits at gpuBarrier, past an array's end, below 0 and of an array of none: each gives 0,
// whatever the array's first element is (the runtime reads that one instead, #2539). Of the GPU's arrays and of the
// block's shared one, of each size of element, of a field of a tuple, and through a function given either array.
// Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles it).
//
//   tslang --emit=exe gpu_barrier_reads.ts -o gpu_barrier_reads.exe     (or tslang --emit=jit gpu_barrier_reads.ts)

type Pair = [x: int, y: number];

@kernel({ block: 64 })
function reads(i: int, at: int, ints: int[], numbers: number[], floats: float[], bytes: u8[], halves: f16[],
    pairs: Pair[], none: number[], out: number[]) {
    gpuBarrier();
    const j = at + i;
    const half: float = halves[j];
    out[i * 8] = ints[j];
    out[i * 8 + 1] = numbers[j];
    out[i * 8 + 2] = floats[j];
    out[i * 8 + 3] = bytes[j];
    out[i * 8 + 4] = half;
    out[i * 8 + 5] = pairs[j].x;
    out[i * 8 + 6] = pairs[j].y;
    out[i * 8 + 7] = none[j];
}

// an array's sum from `from` on, 100 numbers of it whatever its length
function sum(a: int[], from: int): int {
    let s = 0;
    for (let k = 0; k < 100; k++) s += a[from + k];
    return s;
}

@kernel({ block: 64 })
function sums(i: int, a: int[], out: int[]) {
    const tile = gpuShared<int>(64);
    const t = gpuThreadIndex();
    tile[t] = t + 1;
    gpuBarrier();
    out[i * 2] = sum(a, t - 10);
    out[i * 2 + 1] = sum(tile, t - 10);
}

// 1 + 2 + ... of 64 numbers, the 100 from `from` on that are there
function expected(from: int): int {
    let s = 0;
    for (let k = 0; k < 100; k++) if (from + k >= 0 && from + k < 64) s += from + k + 1;
    return s;
}

function main() {
    const n = 50;
    const ints: int[] = [], numbers: number[] = [], floats: float[] = [], bytes: u8[] = [], halves: f16[] = [];
    const pairs: Pair[] = [];
    for (let i = 0; i < n; i++) {
        ints.push(i + 7);
        numbers.push(i + 7);
        floats.push(<float>(i + 7));
        bytes.push(<u8>(i + 7));
        halves.push(<f16>(i + 7));
        pairs.push([i + 7, i + 7]);
    }
    const none = gpuArray<number>(0);
    let wrong = 0;
    for (const at of [0, -20, 20, -1000, 1000]) {
        const out: number[] = [];
        for (let i = 0; i < 64 * 8; i++) out.push(-1);
        gpuLaunch(reads, 64, at, ints, numbers, floats, bytes, halves, pairs, none, out);
        for (let i = 0; i < 64; i++) {
            const j = at + i, there = j >= 0 && j < n ? j + 7 : 0;
            for (let k = 0; k < 8; k++) if (out[i * 8 + k] != (k == 7 ? 0 : there)) wrong++;
        }
    }

    const a: int[] = [], got: int[] = [];
    for (let i = 0; i < 64; i++) a.push(i + 1);
    for (let i = 0; i < 128; i++) got.push(-1);
    gpuLaunch(sums, 64, a, got);
    for (let i = 0; i < 64; i++) {
        if (got[i * 2] != expected(i - 10)) wrong++;
        if (got[i * 2 + 1] != expected(i - 10)) wrong++;
    }
    print(wrong == 0 ? "all right" : "WRONG: " + wrong);
}
