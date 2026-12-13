// npuRun's speed (docs/npu.md): a layer, relu(x·w + b), as one NPU graph against npuMatMul followed by the bias and
// relu on the CPU; warm (the graphs compiled or loaded by the first call), copies included.
//
//   tslang --emit=exe npu_run_bench.ts -o npu_run_bench.exe
function halvesOf(n: int): f16[] {
    const result: f16[] = [];
    for (let i = 0; i < n; i++) {
        const v: number = ((i * 7) % 13) / 13.0 - 0.5;
        result.push(v as f16);
    }
    return result;
}

function bench(m: int, k: int, n: int, reps: int) {
    const x = halvesOf(m * k);
    const w = halvesOf(k * n);
    const b = halvesOf(n);
    const y = halvesOf(m * n);

    npuRun(y, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x, m, k], [w, k, n], [b, n]);
    let start = Date.now();
    for (let r = 0; r < reps; r++)
        npuRun(y, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x, m, k], [w, k, n], [b, n]);
    const fused = (Date.now() - start) / reps;

    npuMatMul(y, x, w, m, n, k);
    start = Date.now();
    for (let r = 0; r < reps; r++) {
        npuMatMul(y, x, w, m, n, k);
        for (let i = 0; i < m; i++)
            for (let j = 0; j < n; j++) {
                const v: number = y[i * n + j];
                const bias: number = b[j];
                const s = v + bias;
                y[i * n + j] = (s > 0 ? s : 0) as f16;
            }
    }
    const separate = (Date.now() - start) / reps;
    print(`${m}x${k}x${n}: one graph ${fused.toFixed(2)} ms, npuMatMul + CPU bias/relu ${separate.toFixed(2)} ms`);
}

function main() {
    bench(256, 1024, 1024, 20);
    bench(1024, 1024, 1024, 10);
    bench(2048, 2048, 2048, 5);
}
