# The NPU: matrix products, graphs of operations and element-wise kernels (`npuMatMul`, `npuRun`, `npuLaunch`)

`npuMatMul` multiplies `f16` matrices on an NPU (a neural processing unit, such as the Intel AI Boost in Core Ultra
processors). It has `gpuMatMul`'s form ([docs/gpu.md](gpu.md)):

```ts
npuMatMul(c, a, b, m, n, k);                          // c = a·b      (a m x k, b k x n, c m x n)
npuMatMul(c, a, b, m, n, k, { transposeB: true });    // c = a·bᵀ     (b n x k)
npuMatMul(c, a, b, m, n, k, { transposeA: true });    // c = aᵀ·b     (a k x m)
```

```ts
function main() {
    const a: f16[] = [1, 2, 3, 4];   // 2 x 2
    const b: f16[] = [5, 6, 7, 8];
    const c: f16[] = [0, 0, 0, 0];
    npuMatMul(c, a, b, 2, 2, 2);
    print(c); // [ 19, 22, 43, 50 ]
}
```

`npuRun` runs more than a product: an arrow of matrix products and element-wise operations, made one NPU graph
(below). `npuLaunch` runs an element-wise `@kernel` as one such graph ([below](#element-wise-kernels-npulaunch)). Both work for executables (`--emit=exe`) and under the JIT (`--emit=jit`). No SDK is needed, OpenVINO included: the
program loads Level Zero's loader (`ze_loader`) and finds the NPU's driver through it, as it does for Intel's GPUs.

Two examples run whole models: [npu-adder](how/examples/npu-adder/README.md), a small transformer trained here, and
[npu-chat](how/examples/npu-chat/README.md), a language model downloaded from Hugging Face.

## The call

- The matrices are flat `f16[]` arrays or `Float16Array`s (a subarray too: its own elements are read or written,
  not a copy), row-major, all three. The NPU computes in `f16`, so arrays of `number` or
  `float` are an error, not narrowed without being asked:
  `npuMatMul's arrays are f16[], Float16Array or NpuArray (the NPU computes in f16): c is 'f32[]', ...`.
- `m`, `n` and `k` are `int`s of 0 or more, and the arrays at least as long as their matrices: otherwise a
  `RangeError` (`npuMatMul: a has 10 elements, m x k is 12`), as for `gpuMatMul`. A longer array is fine: its start is
  used. With `m` or `n` of 0 nothing is done; with `k` of 0, `c` is zeros (the empty sum).
- The options are written in the call, as `true` or `false`. Both transposes at once is an error. There is no
  `accumulate` (`gpuMatMul`'s): `npuMatMul's options are transposeA and transposeB, not 'accumulate'`.
- Any memory model (`-mm=gc`, `-mm=rc` or `-mm=own`): the arrays stay the program's, read and written by the call
  (under `-mm=own` the call borrows them).
- With no NPU the program stops, saying why: `tslang npu: no NPU to run on: no NPU (Level Zero finds no NPU
  device)`. There is no fallback to the CPU or the GPU.

## Graphs of operations: `npuRun`

A whole model made so, trained and run: [a small transformer that adds numbers](how/examples/npu-adder/README.md).

```ts
npuRun(result, (x, w, b) => npuRelu(npuMatMul(x, w) + b), [x, m, k], [w, k, n], [b, n]);
```

`npuRun` runs an arrow on the NPU as one graph: a layer of a network (`relu(x·w + b)` above), a softmax of a product,
a chain of element-wise operations, a convolution block (convolution, batch normalization, relu, pooling), a layer normalization. Its intermediate results stay on the NPU, and its inputs are copied there once:
on the 285K the layer above is 4 to 7 times faster than `npuMatMul` followed by the bias and relu on the CPU
(`test/npu/npu_run_bench.ts`: 1.2 against 5.0 ms at 256 x 1024 x 1024, 2.7 against 19 at 1024³, 17 against 71 at
2048³).

A batch of matrix products is one graph too, `npuRun(c, (a, b) => npuMatMul(a, b), [a, batch, m, k], [b, batch, k,
n])`, or with one weight for the whole batch `[w, k, n]`. Against an `npuMatMul` per matrix (each a graph run and its
copies), on the 285K, warm, copies included (`npu_run_bench.ts`, two runs):

| batch of | one graph | one weight shared | `npuMatMul` each |
|---|---|---|---|
| 32 x 128 x 128 x 128 | 0.9 - 1.2 ms (0.12 - 0.15 TFLOPS) | 0.6 - 0.8 ms | 8.4 - 9.1 ms (0.01 - 0.02 TFLOPS) |
| 8 x 512 x 512 x 512 | 1.8 - 2.0 ms (1.1 - 1.2 TFLOPS) | 1.5 ms | 4.8 - 5.2 ms (0.4 TFLOPS) |
| 16 x 256 x 1024 x 256 | 2.7 - 3.2 ms (0.7 - 0.8 TFLOPS) | 1.6 - 1.9 ms | 9.3 - 10.9 ms (0.2 TFLOPS) |

The smaller the matrices, the more a call's own cost counts: 32 small products are 8 to 10 times faster as one graph.

Against the GPUs, `gpuMatMul` per matrix in floats (`npu_run_bench.ts` built with LLVM's GPU backends; the
integrated GPU with `TSLANG_GPU=level-zero`). "Kept" leaves the arrays on the GPU between runs; "with copies"
writes a and b there and reads c back for each product, as each NPU run does:

| batch of | NPU, one graph | RTX 5080, kept | RTX 5080, with copies | Intel Graphics (285K), kept | with copies |
|---|---|---|---|---|---|
| 32 x 128 x 128 x 128 | 1.1 ms | 0.35 ms | 2.4 ms | 3.1 ms | 5.4 ms |
| 8 x 512 x 512 x 512 | 1.7 ms (1.3 TFLOPS) | 0.22 ms (9.8 TFLOPS) | 3.1 ms | 17 ms (0.13 TFLOPS) | 21 ms |
| 16 x 256 x 1024 x 256 | 2.2 - 2.6 ms | 0.79 ms | 5.5 ms | 22 ms | 28 ms |

The discrete GPU computes several times faster once its arrays are there, but a batch that has to go there and back
is faster on the NPU (1.8 to 2.5 times). The integrated GPU, through this compiler's own matrix kernels, is 3 to 10
times slower than the NPU.
`npuAttention` against the same attention on the GPUs in floats, two ways (`npu_run_bench.ts`'s kernels):

- **per head:** two `gpuMatMul`s and a softmax kernel (a row a thread) for each head;
- **fused:** one kernel for every head, as flash attention does it: a block of 128 threads takes 16 queries and
  goes through the keys a tile at a time in its shared memory (`gpuShared`, `gpuBarrier`), with an online softmax,
  so the scores never go to the GPU's memory; about 16 KB of shared memory a block. Checked against the per-head
  result.

"With copies" writes q, k and v to the GPU and reads the result back each run (two runs each):

| attention | NPU, one graph | RTX 5080 per head, kept / with copies | RTX 5080 fused, kept / with copies |
|---|---|---|---|
| 12 heads, 512 x 64 | 2.4 - 2.5 ms | 5.5 - 5.6 / 7.8 - 8.0 ms | 0.75 / 1.4 ms |
| 12 heads, 512 x 64, causal | 3.7 - 3.8 ms | 5.4 / 7.7 ms | 0.6 / 1.2 - 1.3 ms |
| 32 heads, 1024 x 128, causal | 23 ms (0.75 TFLOPS) | 28 / 40 ms | 6.4 / 12 ms (2.7 TFLOPS) |

The fused kernel puts the RTX 5080 ahead of the NPU (3.2 to 6.4 times, 1.8 to 3.1 with copies); the per-head
version, 3 kernels a head and the scores through the GPU's memory, is behind it.

On the 285K's integrated GPU (`TSLANG_GPU=level-zero`) the per-head version takes 44 ms (12 heads, 512 x 64) and
357 ms (32 heads, 1024 x 128, causal), 9 to 18 times the NPU's time; the fused kernel 298 ms, 156 ms causal, and
2.9 s. That GPU does about 0.3 TFLOPS of dependent multiply-adds where the RTX 5080 does 26, and it runs few
blocks at once when each holds much shared memory (this kernel with 32 KB a block took 700 ms; with 16 KB, 298),
so a kernel shaped for NVIDIA's GPUs is a poor fit there. The NPU is the integrated choice for attention.

- The first argument is the `f16[]` the result is written to, flat, row-major; the second the arrow; then, for each of
  the arrow's parameters in order, its input written in the call as `[array, sizes]`: an `f16[]` and its 1 to 5
  sizes (`[x, m, k]` is an m x k matrix, `[b, n]` a vector). 8 inputs at most.
- Any of the arrays may be a `Float16Array` (or a subarray of one) instead of an `f16[]`: the graph reads and writes
  its own elements, a binary16 each, as JavaScript's `Float16Array` keeps them.
- Several results from one graph: a list of `f16[]`s first, and the arrow a list of as many expressions,
  `npuRun([sums, tops], (g) => [npuSum(g), npuReduceMax(g)], [g, rows, cols])`; each expression its result, written
  to its array (8 at most). A graph run once for them all, rather than once each.
- The arrow is one expression, `(x, ...) => expression` or `(x, ...) => { return expression; }`, made of:
  - its parameters and numbers (constants, `f16` when computed);
  - `+`, `-`, `*`, `/`, `**` and a prefix `-`, element-wise;
  - comparisons (`<`, `<=`, `>`, `>=`, `==`, `!=`), `&&`, `||` and `!`, element-wise: conditions, each element true or
    false, for `c ? x : y` (each element `x`'s where `c` holds, `y`'s where not: `(p) => p < 0 ? 0 : p`). A number
    where a condition is wanted is one where it is not 0; a condition where a number is wanted, or left as the
    result, is 1 or 0 (`npuRun(y, (p) => p > 0 && p < 0.5, [x, n])`). `&&` and `||` are of conditions, not
    JavaScript's operand-picking;
  - `Math.abs`, `sqrt`, `exp`, `log`, `tanh`, `floor`, `ceil`, `pow`, and `Math.max` / `Math.min` of 2 or more;
  - `npuMatMul(x, y, options?)`: the product of two matrices, with `transposeA` / `transposeB` as above; inputs of
    3 or 4 dimensions are batches of matrices (the last two), the leading sizes broadcast;
  - `npuSigmoid(x)`, `npuRelu(x)`, and `npuSoftmax(x)` along the last dimension (each row of a matrix);
  - `npuConv2d(x, w, options?)`: a 2-D convolution of `x` [N, C, H, W] (N images of C channels) by the filters `w`
    [O, C, kh, kw], giving [N, O, H', W']. The options, integers written in the call, each a number for both
    height and width or `[height, width]`: `strides` (1), `pads` (0, added on both sides) and `dilations` (1);
  - with `groups: g` (`npuConv2d(x, w, { groups: 2 })`), a grouped convolution: the input's C channels in g groups,
    each convolved by its O / g of the filters, `w` [O, C / g, kh, kw], as PyTorch's `groups`;
  - `npuDepthwiseConv2d(x, w, options?)`: a convolution of each channel by its own filters (groups of one
    channel), `w` [C x m, 1, kh, kw] for m filters a channel; the options `npuConv2d`'s but groups;
  - `npuConv1d(x, w, options?)`: the same in one dimension, of `x` [N, C, L] (sequences of C channels) by `w`
    [O, C / groups, k], strides, pads and dilations numbers and `groups` as above (`groups: C`, a filter a
    channel, a depthwise one); run as a 2-D convolution of height 1;
  - `npuConv3d(x, w, options?)`: the same in three dimensions, of `x` [N, C, D, H, W] (a volume, or frames of a
    video) by `w` [O, C / groups, kd, kh, kw], each of strides, pads and dilations a number or `[d, h, w]`, and
    `groups` as above. The NPU's compiler takes a 3-D convolution only of constant filters, so the runtime makes
    it a 2-D one: the input's slices along D, one a filter's depth, become channels and the depth a batch; the
    filters are 8 deep at most;
  - `npuMaxPool(x, options)` and `npuAvgPool(x, options)`: pooling of `x` [N, C, H, W], the options written in the
    call as for `npuConv2d`: `kernel` (given), `strides` (the kernel's by default) and `pads` (0). An average is of
    the window's elements in the input, pads left out;
  - `npuMaxPool1d(x, options)`, `npuAvgPool1d(x, options)`: the same of `x` [N, C, L], kernel, strides and pads
    numbers; run as a 2-D pooling of height 1 (an average with pads as the average of the input padded
    with 0s over that of 1s: the NPU's compiler refuses the one of height 1 with pads);
  - `npuGlobalMaxPool(x)`, `npuGlobalAvgPool(x)`: the max or the mean of `x` [N, C, ...] (1-D, 2-D or 3-D) over
    all its axes after N and C, kept as 1s: [N, C, 1, 1] of [N, C, H, W], as ONNX's GlobalMaxPool and
    GlobalAveragePool;
  - `npuMaxPool3d(x, options)`, `npuAvgPool3d(x, options)`: the same of `x` [N, C, D, H, W], each of kernel,
    strides and pads a number or `[d, h, w]`;
  - `npuLayerNorm(x, gamma?, beta?, epsilon?)`: `x` normalized along its last axis, `(x - mean) / sqrt(variance +
    epsilon)`, times `gamma` plus `beta` (each the last axis's size) when given; `epsilon` a number written in the
    call (1e-5 by default);
  - `npuGroupNorm(x, groups, gamma?, beta?, epsilon?)`: `x` [N, C, ...] normalized in `groups` groups of C / groups
    channels each (as PyTorch's `group_norm`), times `gamma` plus `beta` ([C], per channel) when given; `groups` and
    `epsilon` (1e-5 by default) written in the call;
  - `npuGelu(x, { approximate? }?)`: GELU, exact (`"none"`, by default) or with `approximate: "tanh"` its tanh
    approximation, as PyTorch's;
  - `npuAttention(q, k, v, { causal?, scale? }?)`: scaled dot-product attention, `softmax(q kᵀ * scale) v`, of
    queries [..., L, d], keys [..., S, d] and values [..., S, dv] (the leading sizes a batch, or batch and heads),
    giving [..., L, dv]; `causal: true` lets each query see the keys up to its own position (aligned at the top
    left, as PyTorch's `is_causal`); `scale` 1 / sqrt(d) by default. Written in the call;
  - `npuBatchNorm(x, gamma, beta, mean, variance, epsilon?)`: batch normalization as a trained network runs it,
    per channel (axis 1) of `x` [N, C, ...]: `(x - mean) / sqrt(variance + epsilon) * gamma + beta`, the four
    [C] inputs, `epsilon` a number written in the call (1e-5 by default). Broadcasting can't say "per channel" with
    [C] vectors (they line up with the last axis), so this is an operation of its own;
  - `npuReshape(x, [sizes])`: the same elements in another shape, 1 to 5 sizes written in the call, one of them
    `-1` at most (what the elements leave): `npuReshape(conv, [n, -1])` flattens each image;
  - `npuTranspose(x, [order]?)`: the axes in that order (each once), reversed when none is given:
    `npuMatMul(m, npuTranspose(m))`;
  - `npuConcat([a, b, ...], axis?)`: 1 to 8 arrays joined along the axis (0 by default, from the end if negative),
    their other sizes the same: `npuConcat([x, x * 2], -1)`;
  - `npuSlice(x, axis, start, end?, step?)`: the elements from `start` to `end` (not included) along the axis,
    every `step` (1 by default); `start` and `end` from the end when negative and clamped to the axis, as Python's
    slices, `end` the axis's end by default: `npuSlice(m, 0, -2)` is the last two rows;
  - `npuGather(x, indices, axis?)`: the elements of `x` at the indices along the axis (0 by default), the indices
    an input or expression of whole numbers (negative from the end; f16 holds them exactly up to 2048): an embedding
    lookup is `npuGather(table, ids)`; a number index drops the axis, `npuGather(m, 2, 1)` is column 2;
  - `npuScatter(x, indices, updates, axis?)`: `npuGather`'s inverse, `x` with the slices at the indices (whole
    numbers, 0 or more) along the axis (0 by default) replaced by `updates`, whose sizes are `x`'s with the axis's
    replaced by the indices'. With an index given twice, which update lands is not said;
  - `npuTopK(x, k, { axis?, largest? }?)` and `npuTopKIndices`: the `k` largest (or smallest, `largest: false`)
    along the axis (the last by default), sorted, or their indices (as numbers); `k` and the options written in the
    call. Which of equal values comes first is not said;
  - `npuPad(x, pads, { mode?, value? }?)`: `x` padded, `pads` an integer for both sides of every axis or
    `[[before, after], ...]` one pair per axis, written in the call; `mode` `"constant"` (with `value`, 0 by
    default), `"edge"`, `"reflect"` or `"symmetric"`;
  - `npuResize(x, [sizes] | scale, { mode?, alignCorners? }?)`: `x` resized, the last axes to the sizes (1 to 5
    integers), or the last two (one of a vector) scaled by a number (the sizes floored): `npuResize(x, 2)` doubles
    an image's height and width. `mode` `"nearest"` (by default), `"linear"` or `"cubic"`, sampled as PyTorch's
    `interpolate` does, or with `alignCorners: true` as its `align_corners=True`; all written in the call;
  - `npuSum(x, axis?, keepDims?)`, `npuMean`, `npuReduceMax` and `npuReduceMin`: along one axis, the last by
    default (`-1`; an axis from the end when negative), an integer written in the call. The axis is dropped, or kept
    as a size of 1 with `keepDims` `true`, so that the result broadcasts back: `x - npuMean(x, -1, true)` takes each
    row's mean from it. A reduction of a vector is a number (the result array 1 element). Several axes at once are
    written as a list: `npuSum(x, [0, 1])` the sum of a matrix, `npuMean(x, [-2, -1], true)` the mean of each
    image of [N, C, H, W] as [N, C, 1, 1]; each axis once.

  Anything else is an error when the program is compiled, naming it: a variable of the program, say, is not read in
  the arrow (`not 's' (only the arrow's own parameters: give it as an input)`): give it as an input.
- Element-wise operations of different shapes broadcast as NumPy's do, from the last dimension: an m x n matrix plus
  `[b, n]` adds `b` to each row, and a number to every element; a convolution's [N, O, H', W'] plus `[b, O, 1, 1]`
  adds `b` per output channel.

```ts
// a convolution layer, and a layer normalization of each row
npuRun(y, (x, f, b) => npuRelu(npuConv2d(x, f, { pads: 1 }) + b), [x, n, c, h, w], [f, o, c, 3, 3], [b, o, 1, 1]);
npuRun(z, (m) => (m - npuMean(m, -1, true)) / Math.sqrt(npuMean((m - npuMean(m, -1, true)) ** 2, -1, true) + 1e-5),
       [m, rows, cols]);
```
- The shapes are known when the program runs, so they are checked then, and the program stops naming what is wrong:
  `tslang npu: npuRun: npuMatMul of [2, 3] and [2, 3]: the inner sizes differ (3 and 2)`, or a result array shorter
  than the result (`the result has 4 elements ([2, 2]), its array 3`). An input array shorter than its sizes is a
  `RangeError` (`npuRun: input 1 has 4 elements, its sizes 6`).
- A graph is made, compiled and kept per arrow and input sizes, as `npuMatMul`'s are per shape: the first call of a
  new shape compiles (0.05 s for small graphs, about as long as the product alone for big ones); later calls and runs
  reuse it.
- Any memory model (`-mm=gc`, `-mm=rc` or `-mm=own`); the arrays are borrowed by the call.

### Batches of many matrices

The NPU's compiler takes the matrices of a batch one by one where both operands are batches, as attention's two products
are: about 5 ms each, and more the more there are. A transformer's 1000 sequences of 4 heads were 16000 of them, and
took 28 minutes to compile. So a graph with more than 1024 such matrices is compiled for a part of the batch, as many
elements as make 1024, and run for each part:

| [the adder](how/examples/npu-adder/README.md), sequences | compiled whole | in parts |
|---|---|---|
| 64 | 6 s, 8.4 ms a run | (not cut) |
| 200 | 43 s, 19 ms | 5.8 s, 24 ms |
| 1000 | 28 min, 83 ms, 4.9 GB | 6.1 s, 87 ms, 0.2 GB |

It is done only where each element of the batch (the first axis, of every result) is computed from that element alone
and from inputs they all share, by the operations of a transformer: element-wise ones, `npuMatMul`, `npuAttention`,
`npuSoftmax`, `npuLayerNorm`, reductions, reshapes, transposes, slices and joins of the other axes, and `npuGather` of
a shared table. A graph with a convolution or a mean over the batch, say, is compiled whole. So is one whose
`npuReshape` writes the batch's size: write `-1` there. The results are the same. `TSLANG_NPU_VERBOSE=1` says how many
parts ran.

### Inputs reshaped, transposed or sliced

The NPU's compiler (8.5) gets some element-wise operations wrong, with no error, where an operand is reordered or
reshaped first: for `k` of `[2, 4, 1]`, `npuReshape(x, [2, 4, 4, 1]) * npuReshape(k, [2, 4, 1, 1])` multiplied by `k`'s
elements in another order ([#1572](https://github.com/ASDAlexander77/TypeScriptCompiler/issues/1572)). So where an
element-wise operation takes an input through `npuReshape`, `npuTranspose` and `npuSlice` alone, the runtime does them as
it copies the input in, and the NPU has it in its final shape. A reshape costs nothing more; a transpose of a million
elements took 0.3 to 0.5 ms more a run. `TSLANG_NPU_VERBOSE=1` says `folded` for such a graph.

A value computed in the graph (`npuTranspose(x * 2, ...) / y`) is given to the operation the same way: where an operation
of two arrays takes a reshape, transpose or slice of one, the graph is cut there, and the value computed by a graph of
its own is an input of the next. So is a computed value an operation takes as it is, where the result's last size is 1
and one of its arrays is stretched (`Math.max(x, 0) * w` of `[4, 2, 3, 1]` and `[4, 2, 1, 1]`). Each stage is compiled,
and is a run of the NPU: cut in two, a graph of two transposed softmaxes of half a million elements took 4.4 ms a run
and not 2. `TSLANG_NPU_VERBOSE=1` says how many stages ran. Reshape or transpose the inputs rather than what is computed
from them, and leave a last size of 1 out, and nothing is cut.

The compiler also leaves out the `Math.max(q + r, 0)` of some sums where `r` is stretched along the rows (`[16, 16]` and
`[16, 1]`, [#1592](https://github.com/ASDAlexander77/TypeScriptCompiler/issues/1592)): the runtime writes it as
`q + r > 0 ? q + r : 0`, which is right.

### Operations sent another way

The compiler gets more operations wrong, or refuses them, at some sizes
([#1625](https://github.com/ASDAlexander77/TypeScriptCompiler/issues/1625)). The runtime sends these another way, which
gives the numbers they are documented to give:

- `npuPad`'s `"symmetric"`: each axis's elements gathered.
- Poolings: the end of the input that no window reaches is cut off. An average with pads that differ is one of the
  input padded with 0s, divided by the same of 1s; `npuMaxPool1d` has its edge repeated for a pad, and one window of the
  whole input is a reduction. A maximum of an `npuPad` with a number is cut into two stages.
- `npuResize`'s `linear` of a height alone: the array is transposed for it, and back.
- `npuConv3d` with a stride along the depth: the depths are gathered, not sliced.
- `npuMatMul` of batches where one of several sizes is stretched: that array is repeated first. One of a reshape of
  `x * 2` is cut there.

These are the mistakes random graphs found, with `tslang/test/fuzz/npu_fuzz.py`: it makes graphs of 29 operations, computes
them itself, and prints those the NPU has other numbers for. Run it after a driver update:

```
python tslang/test/fuzz/npu_fuzz.py --tslang <path of tslang> --count 200
```

Check a new graph against the CPU once.

## Element-wise kernels: `npuLaunch`

```ts
@kernel
function blend(i: int, a: f16[], b: f16[], out: f16[], scale: number) {
    out[i] = a[i] > 0 ? a[i] * scale + b[i] : b[i];
}

npuLaunch(blend, n, a, b, out, 1.5);   // as gpuLaunch(blend, n, a, b, out, 1.5) on a GPU
```

An NPU runs no kernels, only graphs, so `npuLaunch` runs a `@kernel` that is element-wise: each thread `i` computes
from element `i` of its arrays and from its numbers, and writes element `i`. Followed once, such a body is the graph:
its locals are inlined, an `if` becomes a select of what each branch leaves (`Select`), and each array it writes is a
result. The kernel is the same function the CPU (or `gpuLaunch`) runs.

- The kernel's parameters after its index are `f16[]` or `Float16Array` arrays and numbers (`number`, `int`,
  `float`, `f16`: each an `f16` given to every element). An array may be read and written (`x[i] = x[i] * 2`).
- The body is made of:
  - `const` and `let` locals given a value, and assigned again (`=`, `+=`, `-=`, `*=`, `/=`);
  - assignments of an array's element `i`, with the same operators;
  - `if` / `else` (nested too): where the condition holds, what the then branch left, elsewhere the else branch's
    (or what was there before: an array written in one branch keeps its other elements). A branch's locals are its
    own: one named as a local made before the `if` is an error (on the CPU it would hide that one);
  - and in expressions, what `npuRun`'s arrows have element-wise: `x[i]` of its arrays, its numbers and locals,
    numbers, `+ - * / **`, comparisons, `&& || !`, `? :`, `Math.abs`, `sqrt`, `exp`, `log`, `tanh`, `floor`,
    `ceil`, `pow`, `max`, `min`, `npuSigmoid`, `npuRelu`.
- A kernel may read its neighbours and compare its index too ([below](#neighbours-and-the-index)), run loops it
  unrolls ([Loops](#loops)), and call functions of the program ([Calls](#calls-of-functions)).
- Anything else is an error when the program is compiled, naming it: another element than those
  (`x[i + x[i]]`), a loop whose bounds are not known when
  compiling, a `return`, a call of a function the kernel cannot inline, an array that is not `f16`.
- A local that is an `int` on the CPU (`let p = 0`, or declared so) is given whole numbers only: `p = p + x[i]`, which
  drops the fraction there, is an error. Declare it `let p: f16 = 0`. An int made of numbers alone (`w * h - 1`) is
  computed exactly and rounded to `f16` once, as on the CPU (with a parameter in it, an input of the graph of its own:
  `x[i] * (w + k)` in a loop takes one for each pass). So is one an `if` or `? :` gives one of two values: both are
  made, and what is computed of it later from both (`p = p * 3`), the graph choosing where an array's value decides.
  Two such ints compared (`w > 2048`) are compared as ints. A count (`if (x[i + k] > 0) hits += 1` in a loop) is
  made in the graph, exact while it is known to stay within 2048. One that may pass 2048 and is of more than 8 values,
  or whose text grows too long (`p = p * p` in a loop doubles it), is an error: declare it `f16`.
- `n` elements are computed (an array may be longer: its other elements are kept), `n` of 0 runs nothing. An array
  shorter than `n` is a `RangeError` (`npuLaunch: 'x' has 3 elements, n is 4`).
- A kernel writes up to 8 arrays and reads up to 32 arrays, numbers, windows, strides, gathers and comparisons (a
  graph's results and inputs). A value used more than once (a local, an `if`'s condition) is computed once in the
  graph.
- Any memory model (`-mm=gc`, `-mm=rc` or `-mm=own`), executables and the JIT; the arrays are borrowed by the call.

Each call is a graph run, its arrays copied in and out, compiled once per kernel and `n` (and kept on disk, as
`npuRun`'s are). On the 285K, warm, the kernel above over 64K elements takes 0.55 to 0.65 ms with its copies, over 1M
3.5 ms; the same function called for each element on the CPU, 1.1 and 17 ms. A kernel is worth putting on the NPU
when it is part of a bigger graph - after a matrix product, say, in one `npuRun` - more than alone.
`test/npu/npu_kernels.ts` checks kernels with selects, branches, `op=` and numbers against the CPU.

### Launching by calling: `@npu`

A function marked `@npu` instead of `@kernel` is one that a call launches on the NPU, as a call of an
[`@gpu`](gpu.md#launching-by-calling-gpu) function does on the GPU: `blend(n, a, b, out, 1.5)` is
`npuLaunch(blend, n, a, b, out, 1.5)`.

```ts
@npu
function blend(i: int, a: f16[], b: f16[], out: f16[], scale: number) {
    out[i] = a[i] > 0 ? a[i] * scale + b[i] : b[i];
}

blend(n, a, b, out, 1.5);   // on the NPU, n elements
```

- It has all that `npuLaunch` has and its limits, and the errors name `npuLaunch`: the body is element-wise, in `f16`,
  and there are no grids (`f([w, h], ...)` of an `@gpu` function).
- Calls one after another are one graph, with `npuLaunch`'s and `npuRun`'s among them, as `npuLaunch`'s are.
- Outside kernels an `@npu` function cannot be called on the CPU (every call is a launch); a `@kernel` one can,
  `blend(i, a, b, cpu, 1.5)` running it once for one `i`, which is how a test compares the NPU with the CPU.
- `npuLaunch` takes an `@npu` function as it takes a `@kernel` one.
- A function marked both `@gpu` and `@npu` is an error where it is called: mark it `@kernel`, and call `gpuLaunch` or
  `npuLaunch`.
- It is a function of the program's own file, by its name (a top-level `function`).

`test/npu/npu_call.ts` checks calls, a group followed by a call that reads a neighbour, and fewer elements than the arrays have against the CPU.

### Neighbours and the index

```ts
@kernel
function smooth(i: int, x: f16[], out: f16[], n: int) {
    if (i > 0 && i < n - 1) {
        out[i] = (x[i - 1] + 2 * x[i] + x[i + 1]) * 0.25;
    } else {
        out[i] = x[i];
    }
}

npuLaunch(smooth, n, x, out, n);
```

- **`x[i + k]`, `x[k + i]`, `x[i - k]`**: `k` made of numbers and the kernel's number parameters (`+ - *`), such as
  `x[i - w]` for the row above in a grid `w` wide. The runtime copies the elements `k` to `k + n` of `x` as an input
  of their own (a window), so a read inside the array is what the CPU reads, even past `n` when the array is longer
  (`x[n]`). Where `i + k` is outside the array, the element read is 0. An `if` computes both of its branches on the
  NPU, so a guarded read (`i > 0 ? x[i - 1] : 0`) needs that value; on the CPU or a GPU that read would be past the
  array (a fault).
- **`x[a * i + b]`** (a stride: `x[2 * i]`, `x[2 * i + 1]`, `x[n - 1 - i]`, `a` and `b` made as `k` is) and
  **`x[idx[i]]`** (a gather, `idx` an array of the kernel): the runtime copies the elements read as an input of
  their own, as for a window, on the CPU's side of the memory the NPU shares. A fractional index is truncated, as the
  CPU's element access does (`x[1.5]` is `x[1]`), and the element read outside the array is 0. The array read may be
  shorter than `n` (a lookup table: `table[code[i]]`).
- **Index arrays**: an `f16[]`, an `int[]` or a `number[]`. An `f16` holds every whole number up to 2048, and above
  that only some (even ones to 4096), so an `f16[]` reaches the first 2049 elements exactly; an `int[]` or `number[]`
  reaches any. An `int[]` or `number[]` is only read: writing one is an error naming its type.
- **Their elements as values**: `x[i] + idx[i]`, `idx[i] % w`, `idx[i] < i`, and in an index with `i`
  (`x[idx[i] + i]`): computed on the CPU as the index as a value is (below), in the array's own type.
- **At another element than `i`**: `idx[i + 1]`, `col[start[i] + k]`, `idx[idx[i]]`, at any index made of `i`, numbers
  and such arrays, so one kernel multiplies a sparse matrix (`test/npu/npu_sparse.ts`):

  ```ts
  for (let k = 0; k < start[i + 1] - start[i] && k < 8; k++) {
      const at = start[i] + k;
      s += val[at] * x[col[at]];
  }
  ```

  It is read for every element, one the kernel guards too (`i < n - 1 ? idx[i + 1] : 0`), so it is 0 outside the array.
  An array read only so may be shorter or longer than `n`. Each pass of the loop above takes two of the graph's 32
  inputs, so it makes 15 at most (a row of 15 values), and the CPU does the reads: the NPU multiplies and adds. 262144 rows of 8
  values take 19 ms a call on the 285K, and 41 ms as a loop of the kernel on the CPU (one thread).
- An index may be read through a local: `const j = idx[i]; out[i] = x[j] + y[j]` (two gathers by one index).
- An `int[]` or `number[]` index compared with numbers and number parameters (`j >= 0`, `idx[i] < n`) is a mask the
  runtime makes of its values, exact: an index of "none" (-1, `n`) guards its own read as on the CPU,
  `out[i] = j >= 0 && j < n ? x[j] : -1`. Each comparison is an input of the graph.
- **A scaled and offset index** of an `int[]` or `number[]`: `table[idx[i] * 4 + k]`, a row of a table, the numbers as
  in `x[a * i + b]`; in a loop too (`k` its variable, each pass a gather), and through a local
  (`const row = idx[i] * 4; out[i] = table[row] + table[row + 1]`). One factor and one offset may be any number, as the
  CPU computes them; more steps (`(idx[i] + 1) * 4`) are folded into those two, so there the index is an `int[]`'s and
  the numbers whole: whole literals, loop variables and `int` parameters (a fraction could round otherwise). Other
  indices made of an `int[]`'s or `number[]`'s element are computed on the CPU, slower. An `f16[]`'s index is not scaled or offset: arithmetic on an `f16` rounds as
  an `f16` or not by the other operand's type on the CPU, which the runtime's copy would not follow.
- An `Int32Array` is an index array as an `int[]` is, and a `Float64Array` as a `number[]`.
- An `f16` or `float` parameter in an index rounds it as on the CPU (`x[4097 * s]` reads element 4096 for an `f16` `s`
  of 1); the CPU computes such an index.
- **The index compared** with numbers and number parameters (`i > 0`, `i < n - 1`, `i >= w`): the runtime makes a
  mask of 1s and 0s for it, exact for any `n` (an `f16` index would not be past 2048).
- **The index as a value**: `i / n`, `i % w`, `Math.floor(i / w)`, `Math.sin(i * k / 100)`, `i % 2 == 0`, made of the
  index, an `int[]`'s or `number[]`'s element `i`, numbers, number parameters and loop variables with `+ - * / %`, comparisons and `Math`'s `abs`, `floor`,
  `ceil`, `round`, `trunc`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `pow`, `max` and `min`. The program computes
  it for each element on the CPU, in the kernel's own types, and gives the NPU the result, rounded to `f16` once: so
  `i / n` is right for any `n`, where an `f16` index would round past 2048 and be `Infinity` past 65504. A local made
  so (`const row = Math.floor(i / w)`) keeps its exact value where it is used in another such value or an index, until
  an `if` or an array's value changes it. Met by an array's value (`i * x[i]`), it is an `f16`, as an int is on the CPU; a `number` there
  (`(i / n) * x[i]`) may give a result one `f16` step from the CPU's, and compared with one (`i / n < x[i]`) is compared
  as an `f16`, which can decide otherwise where the two are that close. (An int is compared as an `f16` on the CPU too.)
- An int made of the index is computed so as a whole, `i * p` too where an `if` gave `p` its value (both products are
  made). Divided by such an int (`i / p`) it is an error, as the graph would round the index first: declare `p` `f16`.
- **An element at such an index**: `x[i * i]`, `x[col * w + row]` (a transpose), `x[0]`, `taps[k]` in a loop; also 0
  outside the array. The CPU
  computes each index; `x[a * i + b]` is a stride, which the runtime copies faster.
- Each such value or index costs the CPU about 2 ms for 1M elements (285K): `x[i] + i / n` takes 2.9 ms, `x[i] + n`
  0.85 ms, and the first, alone, 2.7 to 3.2 ms as a loop on the CPU. It pays in a kernel that does more.
  `test/npu/npu_values.ts` checks these against the CPU, exactly, over 70000 elements, and
  `test/npu/npu_index_values.ts` those of an `int[]`, a `number[]` and an `Int32Array`.
- An array read at another element than `i`, or used as an index array, is not one the kernel writes: `x[i] = x[i] + x[i - 1]` is an error, as
  on a GPU each element would read another's old or new value. Given as both (`npuLaunch(smooth, n, x, x, n)`), the
  call stops the program.
- Each window, stride, gather and comparison is an input of the graph: 32 at most with the arrays and numbers.
- Such a call runs when it is made, after the calls before it in a group (its windows, strides and gathers are copies
  of the arrays as those leave them).
- Reductions (`s[0] += x[i]`) are races on a GPU, and not kernels here: `npuRun`'s `npuSum`, `npuMean`, `npuReduceMax` and the
  rest reduce on the NPU.

`test/npu/npu_stencils.ts` checks a guarded stencil, a read of `x[n]`, a run-time offset, masks past 2048 and a
stencil in a group against the CPU; `test/npu/npu_gather.ts` a downsample, a reverse, a permutation, a lookup
table shorter than `n`, fractional indices, indices outside the array, and a stride and a gather in groups;
`test/npu/npu_index.ts` an `int[]` permutation of 5000 elements, fractional `number[]` indices, and two arrays
gathered by one local index (of an `int[]` and of an `f16[]`), and indices of "none" guarding their reads;
`test/npu/npu_rows.ts` rows of a table by a scaled index, in a loop, through a local, guarded, and by an `Int32Array`
(a part of one too) and a `Float64Array`.

### Loops

```ts
@kernel
function filter(i: int, x: f16[], out: f16[], n: int) {
    let s: f16 = 0;
    if (i >= 2 && i < n - 2) {
        for (let k = -2; k <= 2; k++) {
            s += x[i + k] * (3 - k * k);
        }
    }
    out[i] = s * 0.125;
}
```

- `for (let k = a; k < b; k++)`: `a` and `b` known when compiling (numbers, `+ - * /` of them, the variables of loops
  around it), the condition `k < b`, `<=`, `>` or `>=`, the step `k++`, `k--`, `k += c` or `k -= c`. The start and
  the step are whole numbers: `k` is an int, as on the CPU (where `k += 0.5` would drop the fraction). The kernel is
  made with the body once for each `k`, `k` a number there: in values (`3 - k * k`, `k / 2` as a `number`),
  offsets (`x[i + k]`, `x[i + dy * w + dx]` with a number parameter `w`), strides (`x[4 * i + k]`) and comparisons.
- Loops nest. The body is any of the kernel's statements: locals, assignments, `if`s, other loops. A local of the
  body is its own: one named as a local made before the loop is an error (on the CPU it would hide that one).
- The graph grows with each pass: a loop makes 64 passes at most, a kernel 1024 in all, and its graph 490 constants
  and operations (the NPU's takes 1022 nodes) and 32 inputs, each checked when compiling. Each offset a loop reads
  is a window, an input of its own (a 3 x 3 box blur is 9, a 5 x 5 one 25). The driver compiled the largest
  graphs of `test/npu/npu_loops.ts` (27 inputs; some 400 operations) in about a second, once: the graph is kept on
  disk for the next runs.
- **A bound that is a parameter**: where the launch gives it a constant (`npuLaunch(filter, n, x, out, 5)`, or a `const`
  of a number), it is known when compiling, and each launch is unrolled for its own.
- **A bound known only when the program runs** needs the most passes the loop may make too: `k < taps && k < 16`. The
  16 are all in the graph, and the CPU counts how many of them run, exactly, as the loop itself does; what the others
  make is dropped. They cost what they would if they ran, so the most is best kept near what is used. The bound is made
  of the numbers and index values above, so it may be each element's own: `k <= i && k < 6`, `k < length[i] && k < 5`.
  The body may not change it. Each such loop is an input of the graph (one in another loop, an input for each pass of
  that one). A function a kernel calls bounds its loops so too, but a constant it is given is not known when compiling.
  An int it changes (`p = p * 3`) is exact, in the loop and after it. A loop saying
  no most is an error, and so are `break`, `continue` and `while`.

`test/npu/npu_loops.ts` checks a 5-tap filter, a polynomial counted down, a 3 x 3 box blur of a grid (nested loops,
9 windows), strides in a loop, a loop with an `if` and locals of its own, a 5 x 5 blur (27 inputs) and a 64-pass
loop against the CPU; `test/npu/npu_loop_bounds.ts` loops bounded by a parameter and by an element's own bound,
nested, counted down, and of no pass.

### Calls of functions

A kernel may call a function of the program's (declared at the top of the module, not a `@kernel`): its body is
inlined into the graph, its parameters given the arguments' values, as many times as it is called.

```ts
function clamp(v: f16, lo: f16, hi: f16) {
    let r = v;
    if (r < lo) r = lo;
    if (r > hi) r = hi;
    return r;
}

@kernel
function apply(i: int, x: f16[], out: f16[], lo: number) {
    out[i] = clamp(x[i] * x[i] - 10, lo, 20);
}
```

- The function's body is any of a kernel's statements (locals, assignments to them, `if`s, loops it unrolls, calls
  of other functions), and its last statement, its only `return`, gives the value: `return` inside an `if` or a loop
  is an error.
- It is given values: it reads its own parameters and locals only (not a global, not the kernel's), and no array's
  elements; it writes no array. A parameter named as the kernel's index is the function's own.
- Its parameters are declared `f16` or `number`, and so is its return type when it has one. An `int` one is an error:
  on the CPU it drops a value's fraction. A `number` is computed in `f16` here, in double on the CPU.
- A function calling itself, directly or through another, is an error (it cannot be unrolled).
- A call's operations count towards the kernel's 490 as its own would.

`test/npu/npu_calls.ts` checks a helper of one value, one of three with locals and two `if`s, one calling two
others, one with a loop, and one whose parameter is named `i`, against the CPU.

## Calls one after another: one graph

NPU calls written one after another (`npuLaunch`, `npuRun`, `npuMatMul`, two or more statements in a row) run as one
graph: each call's result goes straight to the next call that reads it, without leaving the NPU, and the group pays
one call's fixed cost.

```ts
npuLaunch(first, n, a, b, t);      // t = a * 2 + b
npuLaunch(second, n, t, out);      // reads t: in the same graph
npuRun(rows, (p) => npuSum(p, [1]), [out, 8, 8]);
```

- The calls are kept, not run, until the last of them; then their programs are one program. A call's input that an
  earlier call of the group wrote (the same elements, as many) is that call's result, reshaped if the sizes differ;
  every array the calls write is written back, with its last value.
- A group is only of statements that call these three with names, numbers, `x.length`, arrays of them, `npuRun`'s
  arrow and `npuMatMul`'s options as arguments. A call whose arguments read anything else (`t[0]`, another function's
  result) is not in a group: what it reads must have been computed first.
- When the calls cannot be one graph, they run one at a time, in order, with the same results: an array that is part
  of another one written in the group (a call over fewer elements), a call of no elements, more than 32 inputs or 8
  results, a program over the graph's 1022 nodes. A condition a call leaves is 1 or 0 for the calls after it too,
  as alone. A check that throws (an array shorter than `n`) runs the calls before it first.
  `TSLANG_NPU_GROUP=0` runs every call alone; `TSLANG_NPU_VERBOSE=1` prints each group's program, or why it ran its
  calls one at a time.
- A group is compiled as a graph of its own, once per sizes, as any call's is. A group too big for one graph is not
  split: its calls run one at a time.
- What is worked out for a group is kept for the run (16 groups), and so is which graph a call is: the same calls with
  the same sizes, on other arrays that are one another's in the same way, go to their graph at once. For a group of 7
  calls that is about 0.15 ms less each time (`TSLANG_NPU_VERBOSE=1` says `as before` of such a group).

On the 285K, two kernels one after another (`first` then `second` above), warm: 0.25 to 0.28 ms as one graph against
0.35 to 0.38 ms one at a time with 16 elements, 0.42 to 0.53 against 0.50 to 0.55 ms with 64K, 2.2 to 2.35 against
2.5 to 2.6 ms with 1M. The copies are a small part of a call (the NPU shares the CPU's memory), so the saving is a
call's fixed cost, about 0.1 ms here, and the intermediate arrays' copies. `test/npu/npu_groups.ts` checks groups
against the same kernels on the CPU, and `npu_group_repeat.ts` groups repeated on arrays that are one another's in
changing ways.

## Arrays that stay on the NPU: `NpuArray`

A call copies its arrays into memory the NPU reads. An array many calls read unchanged, as a model's weights, can be
in such memory once:

```ts
const weights = npuArray(w);          // a copy of an f16[] or Float16Array; npuArray(n) is n zeros
npuRun(y, (x, w) => npuMatMul(x, w), [x, 1, 576], [weights, 576, 576]);  // w is not copied
npuWrite(weights, w);                 // other numbers, as many
npuWrite(weights, row, 576 * 3);      // only a part: all of row, from weights' element 576 * 3 on
npuWrite(weights, w, 1152, 576, 100); // 100 elements of w, from w[576] on, to weights' element 1152 and after
const back = npuRead(weights);        // a new f16[]; npuRead(weights, a) reads into a
npuFree(weights);                     // the memory given back now
```

- `npuRun`, `npuMatMul` and `npuLaunch` take one wherever they take an `f16[]`, as an input or a result, with the same
  results and checks. `weights.length` is its number of elements, and it may be longer than the call's sizes. It is an
  array of `f16`, so its type is `NpuArray` alone.
- The CPU's code does not read or write its elements: `weights[0]` is an error, and so is giving it for an `f16[]`.
- `npuWrite(d, a, at, from, count)` writes a part and leaves the rest: `from` is 0 and `count` all that follows if not
  given. A part that does not fit in either array stops the program with a message. It suits an array that grows by a
  few numbers between calls, as a language model's keys and values.
- Only a call's **inputs** are used where they are. A result is copied out as for any array, so a call may write an
  array it reads. These inputs are copied too: those of a call run in parts or in stages (below and above), one the
  graph takes reordered or in part (a transposed view), and what a kernel reads at another element than `i`.
- A call records its graph for the `NpuArray`s it is given, the first time, about 0.1 ms, and keeps that (256 a graph).
  So it is for arrays that last over many calls: for one call, an `f16[]` is as fast.
- An `NpuArray` the program no longer holds gives its memory back: under `-mm=gc` when the collector finds it gone,
  under `-mm=rc` and `-mm=own` with its last reference. Using one after `npuFree` stops the program with a message.

What it saves is the copies, so it depends on how much a call computes with what it reads. A language model writing one
token reads each weight once: [SmolLM2-135M](how/examples/npu-chat/README.md), 270 MB of weights, wrote a token in 22 to
23 ms with its weights in `NpuArray`s and in 37 to 40 ms without, on the 285K (before groups were kept, above). Its keys and values change by
one token's part a call: as `f16[]`s a token took 17.0 to 18.4 ms, as `NpuArray`s written in part 16.1 to 16.7 ms (groups
kept, six runs of each). `test/npu/npu_array.ts` compares every kind of call with the same call on `f16[]`s, bit for bit.

## Precision

A kernel's division may round its `f16` result one step from the CPU's (`s / 9`: the NPU multiplies by the
divisor's reciprocal), and so may a long chain of `+ - *`: `test/npu/npu_calls.ts`, a sum of polynomials, has
elements one step apart (18.0625 and 18.078125). The tests compare those two within 2⁻¹⁰, the others exactly.

That reciprocal is 0 for a divisor over 16384 (it would be below 2⁻¹⁴, the smallest normal `f16`), and so is the
quotient: divide both by 64 first (`(x / 64) / (y / 64)`).

A number smaller than 2⁻¹⁴ (about 0.00006) is 0 to the NPU: `x[i] > 0` is false for it. `x * y + 1` is rounded once by
the graph of a short array (about 4000 elements) and twice, as the CPU does, by a longer one's, so the last bit may differ between the two.

The inputs are `f16`, and the products are summed in `f16` as well: a value past 65504 is `Infinity`, and a sum's
error grows with `k`. Against sums of the same `f16` inputs in `number`s, on an Intel AI Boost (Core Ultra 9 285K),
the largest error was about 3·10⁻⁴ of the largest `|c|` (k up to 4096). `test/npu/npu_matmul.ts` allows
`0.01 · k / 1024` of the largest `|c|`, plus 0.002.

## How it runs

An NPU does not run kernels: it runs graphs of operations (matrix products, convolutions, activations), which the
compiler inside its driver compiles for it. So tslang compiles `npuRun`'s arrow to a short program, postfix (`p0 p1 mm00 p2 add relu`
for the layer above: inputs, constants and operations), and when it runs the runtime writes the program's graph for
the inputs' sizes, working out each operation's shape: OpenVINO's IR, as text (`Parameter`s, `Const`s for the
numbers, the operations, a `Result`), which the runtime
(`lib/TypeScriptAsyncRuntime/NpuRuntime.c`) gives to Level Zero's graph extension (`ZE_extension_graph`, 1.8 or later),
the interface OpenVINO's own NPU plugin uses. `npuMatMul` is the program `p0 p1 mm00` (or `mm01`, `mm10`).

- **Compiling a graph takes time**: 50 ms for a small product, 0.4 s at 1024³, 1 to 1.5 s at 2048³, 8 to 14 s at
  4096³ on the 285K. The driver does not keep them between runs, so tslang does: a compiled graph is kept for the
  run (16 graphs; the least recently used is dropped), and its native blob on disk, where the next run loads it in
  under a millisecond. The cache is `%LOCALAPPDATA%\tslang\npu-cache` on Windows, `$XDG_CACHE_HOME/tslang/npu-cache`
  or `~/.cache/tslang/npu-cache` elsewhere; `TSLANG_NPU_CACHE=<dir>` puts it elsewhere and `TSLANG_NPU_CACHE=0` keeps
  none. A file's name has a hash of the program and sizes, and the compiler's and the driver's versions (a driver
  update compiles again); the file starts with the program and sizes it is for.
- **The arrays are copied** into memory the NPU reads, and the result back out, for each call (for each group of
  calls one after another, above), but for inputs that are `NpuArray`s; `TSLANG_NPU_VERBOSE=1` shows the copies' time and the graph's apart.
- **Long arrays are laid out in rows.** The NPU's compiler makes slow graphs of element-wise operations on a long array
  of one dimension, as every `npuLaunch`'s is. So from 4096 elements on, where a call has no other operations, its graph
  is made for rows of 512, the last one filled up, and the program sees no difference. On the 285K `a[i] * b[i] + 1` of
  `NpuArray`s takes 0.7 ms with 1,000,000 elements (5.85 ms as one line) and 1.0 ms with 2,000,000 (11.55 ms).
  `test/npu/npu_long_lines.ts` checks it.
- **One call at a time**: calls from several threads wait for each other.
- `TSLANG_NPU_VERBOSE=1` prints the NPU, its driver's versions, and for each product whether its graph was compiled or
  loaded, and how long it ran; `TSLANG_NPU_VERBOSE=2` the graphs' IR too.

Level Zero's loader keeps the flags of the first `zeInit` in a process, so the GPU's runtime and the NPU's both
initialize it for all devices (`zeInit(0)`) and pick theirs by type: a program can use the Intel GPU and the NPU.

## Speed

On an Intel Core Ultra 9 285K's NPU (Intel AI Boost; Level Zero reports driver 1005600, compiler 8.5), `f16` products of
n x n x n, warm (the graph already compiled):

| n | NPU, the product alone | `npuMatMul`, with its copies | `gpuMatMul` `float`, the 285K's GPU |
| --- | --- | --- | --- |
| 1024 | 1.9 ms, 1.1 TFLOPS | 1.4 to 2.2 ms, 1.0 to 1.5 TFLOPS | 16 ms, 0.13 TFLOPS |
| 2048 | 9.4 ms, 1.8 TFLOPS | 9.4 to 13 ms, 1.3 to 1.8 TFLOPS | 126 ms, 0.14 TFLOPS |
| 4096 | 62 ms, 2.2 TFLOPS | | |

The first column is from a C program calling the driver directly; the others are `test/npu/npu_matmul_bench.ts`
(`TSLANG_GPU=level-zero` for the integrated GPU, in the same program as the NPU), two runs. The NPU does 8 to 10
times the integrated GPU's `float` products here (in `f16`). A discrete GPU is far ahead of both: an RTX 5080 does
`float` 1024³ in 0.09 ms (24 TFLOPS), 2048³ in 0.52 ms (33).

## Not done

- `npuLaunch` of kernels with a loop of unknown length (more than 64 passes, or no most passes), or that read an
  element at an index made of an `f16` (`x[i + x[i]]`, `x[2 * half[i]]`).
- Results written straight into an `NpuArray`, part of one read (`npuRead` reads all of it), and one of another type
  than `f16`.
- Other NPUs: AMD's and Qualcomm's have no Level Zero driver (DirectML reaches them on Windows).
- Tests on CI, which has no NPU: `test/npu/CMakeLists.txt` compiles the calls and checks the errors; `npu_matmul.ts`,
  `npu_run.ts`, `npu_conv_reduce.ts`, `npu_kernels.ts`, `npu_call.ts`, `npu_stencils.ts`, `npu_gather.ts`, `npu_index.ts`,
  `npu_rows.ts`, `npu_values.ts`, `npu_index_values.ts`, `npu_loops.ts`, `npu_loop_bounds.ts`, `npu_sparse.ts`, `npu_ints.ts`, `npu_batches.ts`, `npu_views.ts`, `npu_pools.ts`, `npu_calls.ts`, `npu_array.ts`,
  `npu_long_lines.ts`,
  `npu_groups.ts` and `npu_group_repeat.ts` run by hand, and so does `test/fuzz/npu_fuzz.py`.
