// Math.random() in a kernel (docs/gpu.md): each GPU thread has random numbers of its own, another set each launch.
// Checked: a million numbers in [0, 1) with the mean and variance of uniform ones, no two neighbours equal, two
// launches apart, a helper function that calls it, a grid's rows apart, pi by Monte Carlo through gpuReduce, the
// kernel called on the CPU too, launches inside gpuBatch, two numbers a thread none repeated, gpuMin and gpuMax, an
// @gpu call, launches that do not wait, a barrier kernel, and a method a subclass overrides. Needs a GPU and its driver, so it is not part of the
// test suite (test/gpu/CMakeLists.txt compiles kernels on these). It prints:
//
//   random: ok
//
//   tslang --emit=exe gpu_random.ts -o gpu_random.exe     (or tslang --emit=jit gpu_random.ts)

@kernel
function fill(i: int, a: number[]) {
    a[i] = Math.random();
}

function between(low: number, high: number): number {
    return low + (high - low) * Math.random();
}

@kernel
function fillBetween(i: int, a: number[]) {
    a[i] = between(10, 20);
}

@kernel
function fillGrid(x: int, y: int, w: int, a: number[]) {
    a[y * w + x] = Math.random();
}

// two numbers a thread: its stream does not run into its neighbour's
@kernel
function fillTwo(i: int, a: number[]) {
    a[2 * i] = Math.random();
    a[2 * i + 1] = Math.random();
}

@kernel
function sample(i: int): number {
    return Math.random();
}

@gpu
function fillByCall(i: int, a: number[]) {
    a[i] = Math.random();
}

// a block's threads share their numbers through shared memory, past a barrier
@kernel
function blockShuffle(i: int, a: number[]) {
    const tile = gpuShared<number>(256);
    const t = gpuThreadIndex();
    tile[t] = Math.random();
    gpuBarrier();
    a[i] = tile[255 - t];
}

class Walker {
    x: number = 0;

    step() {
        this.x = this.x + Math.random();
    }
}

// overrides step: its own numbers, from 10
class Jumper extends Walker {
    step() {
        this.x = this.x + 10 + Math.random();
    }
}

@kernel
function walk(i: int, walkers: Walker[]) {
    walkers[i].step();
}

// 4 points in the unit square: how many fall inside the quarter circle
@kernel
function inside(i: int): int {
    let count = 0;
    for (let s = 0; s < 4; s++) {
        const x = Math.random();
        const y = Math.random();
        if (x * x + y * y < 1) {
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
    const a: number[] = [];
    const b: number[] = [];
    for (let i = 0; i < n; i++) {
        a.push(-1);
        b.push(-1);
    }

    gpuLaunch(fill, n, a);
    let sum: number = 0;
    let squares: number = 0;
    let outside = 0;
    let neighbours = 0;
    for (let i = 0; i < n; i++) {
        const v = a[i];
        if (!(v >= 0 && v < 1)) {
            outside++;
        }
        if (i > 0 && a[i - 1] == v) {
            neighbours++;
        }
        sum += v;
        squares += v * v;
    }
    const mean = sum / n;
    const variance = squares / n - mean * mean;
    check("range " + outside, outside == 0);
    check("mean " + mean, Math.abs(mean - 0.5) < 0.005);
    check("variance " + variance, Math.abs(variance - 1 / 12) < 0.002);
    check("neighbours " + neighbours, neighbours == 0);

    gpuLaunch(fill, n, b);
    let same = 0;
    for (let i = 0; i < n; i++) {
        if (a[i] == b[i]) {
            same++;
        }
    }
    check("launches apart " + same, same < 10);

    gpuLaunch(fillBetween, n, a);
    let low: number = 100;
    let high: number = -100;
    for (let i = 0; i < n; i++) {
        low = Math.min(low, a[i]);
        high = Math.max(high, a[i]);
    }
    check("between " + low + " " + high, low >= 10 && low < 10.01 && high < 20 && high > 19.99);

    // a grid of 512 x 512: the rows' first numbers all differ
    const w = 512;
    const grid: number[] = [];
    for (let i = 0; i < w * w; i++) {
        grid.push(-1);
    }
    gpuLaunch(fillGrid, [w, w], w, grid);
    let rowsSame = 0;
    for (let y = 1; y < w; y++) {
        if (grid[y * w] == grid[(y - 1) * w]) {
            rowsSame++;
        }
    }
    check("grid rows " + rowsSame, rowsSame == 0 && grid[w * w - 1] >= 0);

    // pi: 4 million points
    const hits = gpuReduce(inside, n);
    const pi = (4 * hits) / (n * 4);
    check("pi " + pi, Math.abs(pi - Math.PI) < 0.01);

    // the kernel on the CPU: the CPU's Math.random
    const c: number[] = [-1, -1];
    fill(0, c);
    fill(1, c);
    check("cpu", c[0] >= 0 && c[0] < 1 && c[1] >= 0 && c[0] != c[1]);

    // inside gpuBatch: each launch has numbers of its own too
    const d: number[] = [-1];
    const e: number[] = [-1];
    gpuBatch(() => {
        gpuLaunch(fill, 1, d);
        gpuLaunch(fill, 1, e);
    });
    check("batch", d[0] >= 0 && d[0] < 1 && d[0] != e[0]);

    // two numbers a thread, 2 million: none equal to another (53 random bits: a repeat is a one in 4 million chance)
    const two: number[] = [];
    for (let i = 0; i < 2 * n; i++) {
        two.push(-1);
    }
    gpuLaunch(fillTwo, n, two);
    two.sort((p, q) => p - q);
    let repeats = 0;
    for (let i = 1; i < 2 * n; i++) {
        if (two[i] == two[i - 1]) {
            repeats++;
        }
    }
    check("two a thread " + repeats + " " + two[0] + " " + two[2 * n - 1], repeats == 0 && two[0] >= 0 && two[2 * n - 1] < 1);

    // gpuMin and gpuMax: the least and the greatest of a million
    const least = gpuMin(sample, n);
    const greatest = gpuMax(sample, n);
    check("extremes " + least + " " + greatest, least >= 0 && least < 0.0001 && greatest < 1 && greatest > 0.9999);

    // an @gpu call, and a launch that does not wait (a GpuArray)
    gpuLaunch(fill, n, a);
    fillByCall(n, b);
    same = 0;
    for (let i = 0; i < n; i++) {
        if (a[i] == b[i] || !(b[i] >= 0 && b[i] < 1)) {
            same++;
        }
    }
    check("@gpu " + same, same < 10);
    const onGpu = gpuArray<number>(n);
    gpuLaunch(fill, n, onGpu);
    gpuLaunch(fill, n, onGpu);
    const back = gpuRead(onGpu);
    gpuFree(onGpu);
    let asyncSum: number = 0;
    for (let i = 0; i < n; i++) {
        asyncSum += back[i];
    }
    check("async " + asyncSum / n, Math.abs(asyncSum / n - 0.5) < 0.005 && back[0] != a[0]);

    // a barrier kernel: each thread reads another's number
    const shuffled: number[] = [];
    for (let i = 0; i < 512; i++) {
        shuffled.push(-1);
    }
    gpuLaunch(blockShuffle, 512, shuffled);
    let shuffledWrong = 0;
    for (let i = 0; i < 512; i++) {
        if (!(shuffled[i] >= 0 && shuffled[i] < 1) || (i > 0 && shuffled[i] == shuffled[i - 1])) {
            shuffledWrong++;
        }
    }
    check("barrier " + shuffledWrong, shuffledWrong == 0);

    // a method that calls it, overridden in a subclass
    const walkers: Walker[] = [];
    for (let i = 0; i < 1000; i++) {
        walkers.push(i % 2 == 0 ? new Walker() : new Jumper());
    }
    gpuLaunch(walk, 1000, walkers);
    let walkersWrong = 0;
    for (let i = 0; i < 1000; i++) {
        const x = walkers[i].x;
        const base = i % 2 == 0 ? 0 : 10;
        if (!(x >= base && x < base + 1) || (i > 1 && x == walkers[i - 2].x)) {
            walkersWrong++;
        }
    }
    check("methods " + walkersWrong, walkersWrong == 0);

    print(wrong == 0 ? "random: ok" : "random: wrong " + wrong);
}
