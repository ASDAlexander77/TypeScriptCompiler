// Three small things (docs/gpu.md): a class object that may be null given to a kernel (`p: Particle | null`, and
// `(Particle | null)[]`), an array of a thread's own (gpuLocal<T>(n), on its stack, on the GPU and on the CPU), and
// gpuSync() / gpuTime(fn). Needs a GPU and its driver, so it is not part of the test suite (test/gpu/CMakeLists.txt
// compiles kernels on these). It prints:
//
//   small: ok
//
//   tslang --emit=exe gpu_small.ts -o gpu_small.exe     (or tslang --emit=jit gpu_small.ts)

class Particle {
    x: number = 0;

    constructor(x: number) {
        this.x = x;
    }
}

// a particle that may be null
@kernel
function nudge(i: int, p: Particle | null, out: number[]) {
    out[i] = p ? p.x + i : -1;
}

// an array whose elements may be null
@kernel
function nudgeAll(i: int, ps: (Particle | null)[], out: number[]) {
    const p = ps[i];
    out[i] = p ? p.x * 2 : -1;
}

// each thread sorts 8 numbers of its own (an insertion sort in gpuLocal), and gives its median
@kernel
function median(i: int, values: number[], out: number[]) {
    const own = gpuLocal<number>(8);
    for (let j = 0; j < 8; j++) {
        const v = values[i * 8 + j];
        let k = j;
        while (k > 0 && own[k - 1] > v) {
            own[k] = own[k - 1];
            k--;
        }
        own[k] = v;
    }
    out[i] = (own[3] + own[4]) / 2;
}

@kernel
function scale(i: int, a: number[]) {
    a[i] = a[i] * 2;
}

function main() {
    let wrong = 0;

    const out: number[] = [0, 0, 0, 0];
    gpuLaunch(nudge, 4, new Particle(10), out);
    if (out[0] != 10 || out[3] != 13) {
        print("nudge", out[0], out[3]);
        wrong++;
    }
    gpuLaunch(nudge, 4, null, out);
    if (out[0] != -1 || out[3] != -1) {
        print("nudge null", out[0], out[3]);
        wrong++;
    }

    const ps: (Particle | null)[] = [new Particle(1), null, new Particle(3), null];
    gpuLaunch(nudgeAll, 4, ps, out);
    if (out[0] != 2 || out[1] != -1 || out[2] != 6 || out[3] != -1) {
        print("nudgeAll", out[0], out[1], out[2], out[3]);
        wrong++;
    }

    // 1000 threads, 8 numbers each, on the GPU and on the CPU
    const n = 1000;
    const values: number[] = [];
    for (let i = 0; i < n * 8; i++) {
        values.push((i * 7919) % 1000);
    }
    const gpu: number[] = [];
    const cpu: number[] = [];
    for (let i = 0; i < n; i++) {
        gpu.push(0);
        cpu.push(0);
    }
    gpuLaunch(median, n, values, gpu);
    for (let i = 0; i < n; i++) {
        median(i, values, cpu);
    }
    for (let i = 0; i < n; i++) {
        if (gpu[i] != cpu[i]) {
            if (wrong < 5) {
                print("median", i, gpu[i], cpu[i]);
            }
            wrong++;
        }
    }

    // gpuTime: the launches' time, their kernels waited for; gpuSync inside a batch
    const a: number[] = [];
    for (let i = 0; i < 100000; i++) {
        a.push(1);
    }
    let synced = 0;
    const ms = gpuTime(() => {
        gpuBatch(() => {
            for (let s = 0; s < 10; s++) {
                gpuLaunch(scale, a.length, a);
            }
            gpuSync();
            synced = 1;
        });
    });
    if (!(ms >= 0) || synced != 1 || a[0] != 1024 || a[a.length - 1] != 1024) {
        print("time", ms, a[0]);
        wrong++;
    }

    print(wrong == 0 ? "small: ok" : "small: wrong " + wrong);
}
