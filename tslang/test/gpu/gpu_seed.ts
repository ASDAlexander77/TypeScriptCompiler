// gpuSeed(s) (docs/gpu.md): the kernels' Math.random numbers are the same each run after it. Checked: the same seed
// gives the same million numbers, a launch after it others, another seed others, gpuReduce of a count, gpuMin and a
// grid repeat too, as do kernels of other block shapes, and the numbers are still uniform. Needs a GPU and its
// driver, so it is not part of the test suite (test/gpu/CMakeLists.txt compiles kernels on these). It prints:
//
//   seed: ok
//
//   tslang --emit=exe gpu_seed.ts -o gpu_seed.exe     (or tslang --emit=jit gpu_seed.ts)

@kernel
function fill(i: int, a: number[]) {
    a[i] = Math.random();
}

@kernel
function fillGrid(x: int, y: int, w: int, a: number[]) {
    a[y * w + x] = Math.random();
}

// the same kernels in blocks of their own: a thread's numbers are its place's, whatever the block
@kernel({ block: 64 })
function fillSmallBlocks(i: int, a: number[]) {
    a[i] = Math.random();
}

@kernel({ block: [8, 32] })
function fillGridTallBlocks(x: int, y: int, w: int, a: number[]) {
    a[y * w + x] = Math.random();
}

@kernel
function sample(i: int): number {
    return Math.random();
}

@kernel
function below(i: int): int {
    return Math.random() < 0.5 ? 1 : 0;
}

function filled(n: int): number[] {
    const a: number[] = [];
    for (let i = 0; i < n; i++) {
        a.push(-1);
    }
    return a;
}

function differences(a: number[], b: number[]): int {
    let count = 0;
    for (let i = 0; i < a.length; i++) {
        if (a[i] != b[i]) {
            count++;
        }
    }
    return count;
}

function main() {
    let wrong = 0;
    const check = (what: string, ok: boolean) => {
        if (!ok) {
            print("wrong:", what);
            wrong++;
        }
    };

    const n = 1000000;
    const a = filled(n);
    const b = filled(n);
    const c = filled(n);

    gpuSeed(42);
    gpuLaunch(fill, n, a);
    gpuLaunch(fill, n, c);
    gpuSeed(42);
    gpuLaunch(fill, n, b);
    check("same seed " + differences(a, b), differences(a, b) == 0);
    check("the launch after " + differences(a, c), differences(a, c) > n - 10);

    // the launch after the seed's second time is the first time's second
    gpuLaunch(fill, n, b);
    check("the launch after, again " + differences(c, b), differences(c, b) == 0);

    gpuSeed(43);
    gpuLaunch(fill, n, b);
    check("another seed " + differences(a, b), differences(a, b) > n - 10);

    let sum: number = 0;
    for (let i = 0; i < n; i++) {
        sum += a[i];
    }
    check("mean " + sum / n, Math.abs(sum / n - 0.5) < 0.005);

    // a count and a least: the same (a sum of numbers can differ in its last bits, added in another order)
    gpuSeed(7);
    const s1 = gpuReduce(below, n);
    const m1 = gpuMin(sample, n);
    gpuSeed(7);
    const s2 = gpuReduce(below, n);
    const m2 = gpuMin(sample, n);
    check("gpuReduce " + s1 + " " + s2, s1 == s2 && Math.abs(s1 / n - 0.5) < 0.005);
    check("gpuMin " + m1 + " " + m2, m1 == m2 && m1 < 0.0001);

    // index i's numbers in a reduce are those of i in a launch: the least of a (seed 42) is gpuMin's of seed 42
    let least: number = 1;
    for (let i = 0; i < n; i++) {
        least = Math.min(least, a[i]);
    }
    gpuSeed(42);
    const m3 = gpuMin(sample, n);
    check("reduce as launch " + m3 + " " + least, m3 == least);

    const w = 300;
    const g1 = filled(w * w);
    const g2 = filled(w * w);
    gpuSeed(-5);
    gpuLaunch(fillGrid, [w, w], w, g1);
    gpuSeed(-5);
    gpuLaunch(fillGrid, [w, w], w, g2);
    check("grid " + differences(g1, g2), differences(g1, g2) == 0 && g1[w * w - 1] >= 0);

    // another block shape, the same numbers
    gpuSeed(42);
    gpuLaunch(fillSmallBlocks, n, b);
    check("blocks of 64 " + differences(a, b), differences(a, b) == 0);
    gpuSeed(-5);
    gpuLaunch(fillGridTallBlocks, [w, w], w, g2);
    check("blocks of 8 x 32 " + differences(g1, g2), differences(g1, g2) == 0);

    // inside gpuBatch
    const d = filled(1000);
    const e = filled(1000);
    gpuSeed(1);
    gpuBatch(() => gpuLaunch(fill, 1000, d));
    gpuSeed(1);
    gpuBatch(() => gpuLaunch(fill, 1000, e));
    check("batch " + differences(d, e), differences(d, e) == 0 && d[0] >= 0);

    print(wrong == 0 ? "seed: ok" : "seed: wrong " + wrong);
}
