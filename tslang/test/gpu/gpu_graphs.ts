// Launches that repeat are replayed as graphs on NVIDIA's GPUs (docs/gpu.md): the results have to be those of the
// launches one by one. Runs of launches, picked at random from a few that repeat, are changed at random: other
// arguments, a launch more, less or another in the middle, another size, a read, a write or a freed array between. Each
// step depends on the order, and each array is compared with the same kernels run on the CPU. Needs a GPU and its
// driver, so it is not part of the test suite.
//
//   tslang --emit=exe gpu_graphs.ts -o gpu_graphs.exe     (or tslang --emit=jit gpu_graphs.ts)
//   TSLANG_GPU_VERBOSE=1: says how many launches were replayed; TSLANG_GPU_GRAPHS=0: none

const size = 300, arrays = 4;

@kernel
function scale(i: int, a: int[], by: int, plus: int) { a[i] = a[i] * by + plus; }

@kernel
function mix(i: int, a: int[], b: int[], by: int) { a[i] = (a[i] ^ (b[i] >> 3)) + by; }

@kernel
function turn(i: int, a: int[], b: int[], n: int) { a[i] = b[n - 1 - i] - i; }

let seed = 12345;
function random(n: int): int {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return (seed >> 8) % n;
}

class Step {
    constructor(public kind: int, public to: int, public from: int, public n: int) { }
}

function step(): Step {
    const to = random(arrays);
    return new Step(random(3), to, (to + 1 + random(arrays - 1)) % arrays, random(4) == 0 ? 100 : size);
}

const onGpu: GpuArray<int>[] = [];
const onCpu: int[][] = [];

function launch(s: Step, by: int) {
    const a = onCpu[s.to], b = onCpu[s.from];
    if (s.kind == 0) {
        gpuLaunch(scale, s.n, onGpu[s.to], by * 2 + 1, s.to);
        for (let i = 0; i < s.n; i++) scale(i, a, by * 2 + 1, s.to);
    } else if (s.kind == 1) {
        gpuLaunch(mix, s.n, onGpu[s.to], onGpu[s.from], by);
        for (let i = 0; i < s.n; i++) mix(i, a, b, by);
    } else {
        gpuLaunch(turn, s.n, onGpu[s.to], onGpu[s.from], s.n);
        for (let i = 0; i < s.n; i++) turn(i, a, b, s.n);
    }
}

function same(k: int): boolean {
    const got = gpuRead(onGpu[k]);
    for (let i = 0; i < size; i++) if (got[i] != onCpu[k][i]) return false;
    return true;
}

function main() {
    for (let k = 0; k < arrays; k++) {
        const a: int[] = [];
        for (let i = 0; i < size; i++) a.push(i * (k + 3));
        onGpu.push(gpuArray(a));
        onCpu.push(a);
    }
    // lengths around the runtime's: a graph is of 8 to 64 launches
    const runs: Step[][] = [];
    for (const n of [5, 8, 9, 20, 63, 64, 65, 130]) {
        const run: Step[] = [];
        for (let i = 0; i < n; i++) run.push(step());
        runs.push(run);
    }
    // two that start the same
    const twin: Step[] = [];
    for (let i = 0; i < 15; i++) {
        const s = runs[3][i];
        twin.push(new Step(s.kind, s.to, s.from, s.n));
    }
    runs.push(twin);

    let wrong = 0, launches = 0;
    for (let round = 0; round < 1200; round++) {
        const run = runs[random(3) > 0 ? round % 3 + 3 : random(runs.length)];
        const change = random(6), at = random(run.length), by = random(3);
        for (let i = 0; i < run.length; i++) {
            if (i == at) {
                if (change == 0) launch(step(), by); // one more
                else if (change == 1) continue; // one less
                else if (change == 2) { launch(step(), 7); continue; } // another
                else if (change == 3) {
                    const k = random(arrays), kind = random(3);
                    if (kind == 0) { if (!same(k)) wrong++; }
                    else if (kind == 1) {
                        for (let j = 0; j < 10; j++) onCpu[k][j] = round;
                        gpuWrite(onGpu[k], onCpu[k], 0, 0, 10);
                    } else {
                        gpuFree(onGpu[k]);
                        onGpu[k] = gpuArray(onCpu[k]);
                    }
                }
            }
            launch(run[i], change == 4 ? i : by);
            launches++;
        }
        if (random(4) > 0) for (let k = 0; k < arrays; k++) if (!same(k)) wrong++;
    }
    for (let k = 0; k < arrays; k++) if (!same(k)) wrong++;

    // more runs than the runtime remembers, each three times
    for (let r = 0; r < 100; r++) {
        const run: Step[] = [];
        for (let i = 0; i < 10; i++) run.push(step());
        for (let t = 0; t < 4; t++) {
            for (const s of run) launch(s, t);
            if (!same(run[9].to)) wrong++;
        }
    }
    print(launches > 20000 ? "launched" : "too few", wrong == 0 ? "all right" : "WRONG: " + wrong);
}
