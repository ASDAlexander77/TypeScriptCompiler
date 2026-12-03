// Copies of many sizes (docs/gpu.md, "What a launch costs"): through the GPU memory a launch keeps for the next one,
// and through page-locked buffers in 4 MB pieces (lengths below a piece, of exactly one, between and past them),
// and in gpuBatch, where an array new to the batch is copied in while the kernel before it runs. Each element comes
// back as the CPU computes it. Needs a GPU and its driver, so it is not part of the test suite. It prints:
//
//   copies: ok
//
//   tslang --emit=exe gpu_copies.ts -o gpu_copies.exe     (or tslang --emit=jit gpu_copies.ts)

@kernel
function bump(i: int, a: number[]) {
    a[i] = a[i] * 2 + 1;
}

@kernel
function heavy(i: int, a: number[], out: number[]) {
    let x = a[i];
    for (let k = 0; k < 50; k++) x = x * 0.5 + 1;
    out[i] = x;
}

function cpuHeavy(v: number): number {
    let x = v;
    for (let k = 0; k < 50; k++) x = x * 0.5 + 1;
    return x;
}

function check(n: int): int {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i);
    gpuLaunch(bump, n, a);
    let bad = 0;
    for (let i = 0; i < n; i++) if (a[i] != i * 2 + 1) bad++;
    return bad;
}

function main() {
    // 524288 numbers are 4 MB, one piece
    const sizes: int[] = [1, 100, 524287, 524288, 524289, 1048576, 1048577, 3000001, 4194304, 4194305, 5000003];
    let bad = 0;
    for (const n of sizes) {
        const b = check(n);
        if (b != 0) print("size " + n + ": " + b + " wrong");
        bad += b;
    }
    // the same sizes again, in the memory the launches before kept
    for (const n of sizes) bad += check(n);

    // chunks of work in a batch, each with arrays of its own
    const n = 1048576 + 3;
    const chunks: number[][] = [];
    const outs: number[][] = [];
    for (let c = 0; c < 6; c++) {
        const a: number[] = [];
        const o: number[] = [];
        for (let i = 0; i < n; i++) {
            a.push((i + c) % 97);
            o.push(-1);
        }
        chunks.push(a);
        outs.push(o);
    }
    gpuBatch(() => {
        for (let c = 0; c < 6; c++) gpuLaunch(heavy, n, chunks[c], outs[c]);
    });
    for (let c = 0; c < 6; c++) {
        for (let i = 0; i < n; i++) if (outs[c][i] != cpuHeavy((i + c) % 97)) bad++;
    }

    print(bad == 0 ? "copies: ok" : "copies: wrong " + bad);
}
