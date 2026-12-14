// npuRun's speed (docs/npu.md): a layer, relu(x·w + b), as one NPU graph against npuMatMul followed by the bias and
// relu on the CPU; a batch of matrix products as one graph against an npuMatMul per matrix and against gpuMatMul's
// float products on the GPU; and attention, against the GPU's (gpuMatMul and a softmax kernel per head). Warm (the graphs compiled or loaded by the first call), the NPU's copies
// included. Needs a build with LLVM's GPU backends (for gpuMatMul); on Intel run with TSLANG_GPU=level-zero to compare
// the integrated GPU.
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

// a batch of `batch` products [m, k]·[k, n]: one graph of [batch, m, k]·[batch, k, n] against an npuMatMul each, and
// against one weight shared by the batch ([batch, m, k]·[k, n], broadcast)
function floatsOf(n: int): float[] {
    const result: float[] = [];
    for (let i = 0; i < n; i++) result.push(((i * 7) % 13) / 13.0 - 0.5);
    return result;
}

// the same batch on the GPU, a gpuMatMul per matrix (floats): its arrays kept on the GPU, and with each product's
// copies (a and b there, c back) as the NPU's runs have
function benchBatchGpu(batch: int, m: int, k: int, n: int, reps: int): string {
    const as: float[][] = [], bs: float[][] = [], cs: float[][] = [];
    const ga: GpuArray<float>[] = [], gb: GpuArray<float>[] = [], gc: GpuArray<float>[] = [];
    for (let i = 0; i < batch; i++) {
        as.push(floatsOf(m * k));
        bs.push(floatsOf(k * n));
        cs.push(floatsOf(m * n));
        ga.push(gpuArray(as[i]));
        gb.push(gpuArray(bs[i]));
        gc.push(gpuArray<float>(m * n));
    }

    for (let i = 0; i < batch; i++) gpuMatMul(gc[i], ga[i], gb[i], m, n, k);
    gpuSync();
    const kept = gpuTime(() => {
        for (let r = 0; r < reps; r++)
            for (let i = 0; i < batch; i++) gpuMatMul(gc[i], ga[i], gb[i], m, n, k);
    }) / reps;
    const copied = gpuTime(() => {
        for (let r = 0; r < reps; r++)
            for (let i = 0; i < batch; i++) {
                gpuWrite(ga[i], as[i]);
                gpuWrite(gb[i], bs[i]);
                gpuMatMul(gc[i], ga[i], gb[i], m, n, k);
                gpuRead(gc[i], cs[i]);
            }
    }) / reps;
    const flops = 2.0 * batch * m * n * k;
    return `gpu float ${kept.toFixed(2)} ms (${(flops / (kept * 1e9)).toFixed(2)} TFLOPS) kept there, ${copied.toFixed(2)} ms with copies`;
}

function benchBatch(batch: int, m: int, k: int, n: int, reps: int) {
    const a = halvesOf(batch * m * k);
    const b = halvesOf(batch * k * n);
    const c = halvesOf(batch * m * n);
    const flops = 2.0 * batch * m * n * k;

    npuRun(c, (a, b) => npuMatMul(a, b), [a, batch, m, k], [b, batch, k, n]);
    let start = Date.now();
    for (let r = 0; r < reps; r++) npuRun(c, (a, b) => npuMatMul(a, b), [a, batch, m, k], [b, batch, k, n]);
    const one = (Date.now() - start) / reps;

    npuRun(c, (a, w) => npuMatMul(a, w), [a, batch, m, k], [b, k, n]);
    start = Date.now();
    for (let r = 0; r < reps; r++) npuRun(c, (a, w) => npuMatMul(a, w), [a, batch, m, k], [b, k, n]);
    const shared = (Date.now() - start) / reps;

    // the same products one call each, from arrays of their own (made once, not timed)
    const as: f16[][] = [], bs: f16[][] = [], cs: f16[][] = [];
    for (let i = 0; i < batch; i++) {
        as.push(halvesOf(m * k));
        bs.push(halvesOf(k * n));
        cs.push(halvesOf(m * n));
    }
    npuMatMul(cs[0], as[0], bs[0], m, n, k);
    start = Date.now();
    for (let r = 0; r < reps; r++)
        for (let i = 0; i < batch; i++) npuMatMul(cs[i], as[i], bs[i], m, n, k);
    const each = (Date.now() - start) / reps;

    const tflops = (ms: number) => (flops / (ms * 1e9)).toFixed(2);
    print(`batch ${batch} of ${m}x${k}x${n}: one graph ${one.toFixed(2)} ms (${tflops(one)} TFLOPS), one weight ${shared.toFixed(2)} ms, ` +
          `npuMatMul each ${each.toFixed(2)} ms (${tflops(each)} TFLOPS); ${benchBatchGpu(batch, m, k, n, reps)}`);
}

// each row of scores [rows, cols] times scale, the keys after the row's query masked when causal, softmax'd in place
@kernel
function softmaxRows(i: int, scores: float[], cols: int, length: int, scale: float, causal: int) {
    const row = i * cols;
    const query = i % length;
    const masked: float = -3.0e38;
    let top: float = masked;
    for (let j = 0; j < cols; j++) {
        // an if, not a ?: of a literal and a float (a union, whose conversion could throw: the GPU throws nothing)
        let s: float = scores[row + j] * scale;
        if (causal != 0 && j > query) s = masked;
        scores[row + j] = s;
        if (s > top) top = s;
    }
    let total: float = 0;
    for (let j = 0; j < cols; j++) {
        const e: float = Math.exp(scores[row + j] - top);
        scores[row + j] = e;
        total = total + e;
    }
    for (let j = 0; j < cols; j++) scores[row + j] = scores[row + j] / total;
}

// the same attention on the GPU in floats, per head: s = q·kᵀ (gpuMatMul), softmax (a kernel, a row a thread),
// o = s·v (gpuMatMul); its arrays kept there, and with each head's copies (q, k, v there, o back)
function benchAttentionGpu(heads: int, length: int, size: int, causal: boolean, reps: int): string {
    const qs: float[][] = [], ks: float[][] = [], vs: float[][] = [], os: float[][] = [];
    const gq: GpuArray<float>[] = [], gk: GpuArray<float>[] = [], gv: GpuArray<float>[] = [];
    const gs: GpuArray<float>[] = [], go: GpuArray<float>[] = [];
    for (let h = 0; h < heads; h++) {
        qs.push(floatsOf(length * size));
        ks.push(floatsOf(length * size));
        vs.push(floatsOf(length * size));
        os.push(floatsOf(length * size));
        gq.push(gpuArray(qs[h]));
        gk.push(gpuArray(ks[h]));
        gv.push(gpuArray(vs[h]));
        gs.push(gpuArray<float>(length * length));
        go.push(gpuArray<float>(length * size));
    }

    const scale: float = 1 / Math.sqrt(size);
    const mask = causal ? 1 : 0;
    const head = (h: int) => {
        gpuMatMul(gs[h], gq[h], gk[h], length, length, size, { transposeB: true });
        gpuLaunch(softmaxRows, length, gs[h], length, length, scale, mask);
        gpuMatMul(go[h], gs[h], gv[h], length, size, length);
    };
    for (let h = 0; h < heads; h++) head(h);
    gpuSync();
    const kept = gpuTime(() => {
        for (let r = 0; r < reps; r++)
            for (let h = 0; h < heads; h++) head(h);
    }) / reps;
    const copied = gpuTime(() => {
        for (let r = 0; r < reps; r++)
            for (let h = 0; h < heads; h++) {
                gpuWrite(gq[h], qs[h]);
                gpuWrite(gk[h], ks[h]);
                gpuWrite(gv[h], vs[h]);
                head(h);
                gpuRead(go[h], os[h]);
            }
    }) / reps;

    // the softmax checked once against the NPU's shape of things: each row of the last head sums to 1
    const sums = gpuRead(gs[heads - 1]);
    let worst = 0.0;
    for (let i = 0; i < length; i++) {
        let total = 0.0;
        for (let j = 0; j < length; j++) total += sums[i * length + j];
        worst = Math.max(worst, Math.abs(total - 1));
    }
    const flops = 4.0 * heads * length * length * size;
    return `gpu float ${kept.toFixed(2)} ms (${(flops / (kept * 1e9)).toFixed(2)} TFLOPS) kept there, ${copied.toFixed(2)} ms with copies` +
           (worst > 0.001 ? ` (SOFTMAX WRONG: a row sums to 1 +- ${worst})` : "");
}

// attention of `heads` heads, `length` queries and keys of `size`: softmax(q·kᵀ / sqrt(size))·v as one graph
function benchAttention(heads: int, length: int, size: int, causal: boolean, reps: int) {
    const q = halvesOf(heads * length * size);
    const k = halvesOf(heads * length * size);
    const v = halvesOf(heads * length * size);
    const o = halvesOf(heads * length * size);
    const flops = 4.0 * heads * length * length * size;

    if (causal) npuRun(o, (q, k, v) => npuAttention(q, k, v, { causal: true }), [q, heads, length, size], [k, heads, length, size], [v, heads, length, size]);
    else npuRun(o, (q, k, v) => npuAttention(q, k, v), [q, heads, length, size], [k, heads, length, size], [v, heads, length, size]);
    const start = Date.now();
    for (let r = 0; r < reps; r++) {
        if (causal) npuRun(o, (q, k, v) => npuAttention(q, k, v, { causal: true }), [q, heads, length, size], [k, heads, length, size], [v, heads, length, size]);
        else npuRun(o, (q, k, v) => npuAttention(q, k, v), [q, heads, length, size], [k, heads, length, size], [v, heads, length, size]);
    }
    const time = (Date.now() - start) / reps;
    print(`attention ${heads} heads, ${length} x ${size}${causal ? ", causal" : ""}: npu ${time.toFixed(2)} ms (${(flops / (time * 1e9)).toFixed(2)} TFLOPS); ` +
          benchAttentionGpu(heads, length, size, causal, reps));
}

function main() {
    bench(256, 1024, 1024, 20);
    bench(1024, 1024, 1024, 10);
    bench(2048, 2048, 2048, 5);

    benchBatch(32, 128, 128, 128, 20);
    benchBatch(8, 512, 512, 512, 10);
    benchBatch(16, 256, 1024, 256, 10);

    benchAttention(12, 512, 64, false, 10);
    benchAttention(12, 512, 64, true, 10);
    benchAttention(32, 1024, 128, true, 5);
}
