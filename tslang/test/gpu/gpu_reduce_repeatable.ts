// gpuReduce's sums are the same, to the last bit, on every run (docs/gpu.md): each block adds up its threads' sums
// in the same pairs, with no atomics. Sums of a million numbers and floats whose order matters, made 20 times each,
// and a seeded Math.random sum; then gpuMin and gpuMax. Needs a GPU and its driver, so it is not part of the test
// suite (test/gpu/CMakeLists.txt compiles kernels on these). It prints:
//
//   reduce repeatable: ok
//
//   tslang --emit=exe gpu_reduce_repeatable.ts -o gpu_reduce_repeatable.exe     (or tslang --emit=jit gpu_reduce_repeatable.ts)

@kernel
function value(i: int, a: number[]): number {
    return a[i];
}

@kernel
function floatValue(i: int, a: float[]): float {
    return a[i];
}

@kernel
function randomValue(i: int): number {
    return Math.random() * 1e-3 + 1e10 * (i % 2 == 0 ? 1 : -1);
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
    const f: float[] = [];
    let seed = 11;
    for (let i = 0; i < n; i++) {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        // big and small values of both signs: their sum depends on the order they are added in
        const x = (seed / 2147483648 - 0.5) * (i % 3 == 0 ? 1e12 : 1e-3);
        a.push(x);
        f.push(x);
    }

    const first = gpuReduce(value, n, a);
    const firstFloat = gpuReduce(floatValue, n, f);
    let differ = 0;
    for (let run = 0; run < 20; run++) {
        if (gpuReduce(value, n, a) !== first) differ++;
        if (gpuReduce(floatValue, n, f) !== firstFloat) differ++;
    }
    check("sums that differ " + differ, differ == 0);

    // the same sum inside gpuBatch, and of fewer than a block, and of none
    let inBatch: number = 0;
    gpuBatch(() => {
        inBatch = gpuReduce(value, n, a);
    });
    check("in a batch " + inBatch + " " + first, inBatch === first);
    check("of a few", gpuReduce(value, 3, a) === a[0] + a[1] + a[2]);
    check("of none", gpuReduce(value, 0, a) === 0);

    // close to the CPU's (in another order)
    let cpu: number = 0;
    for (let i = 0; i < n; i++) cpu += a[i];
    check("near the CPU's " + first + " " + cpu, Math.abs(first - cpu) <= Math.abs(cpu) * 1e-9);

    // seeded random numbers: the same seed, the same sum
    gpuSeed(5);
    const r1 = gpuReduce(randomValue, n);
    gpuSeed(5);
    const r2 = gpuReduce(randomValue, n);
    check("seeded " + r1 + " " + r2, r1 === r2);

    check("min and max", gpuMin(value, n, a) === gpuMin(value, n, a) && gpuMax(value, n, a) === gpuMax(value, n, a));

    print(wrong == 0 ? "reduce repeatable: ok" : "reduce repeatable: wrong " + wrong);
}
