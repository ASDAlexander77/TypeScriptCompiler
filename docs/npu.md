# Matrix products on the NPU (`npuMatMul`)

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

It works for executables (`--emit=exe`) and under the JIT (`--emit=jit`). No SDK is needed, OpenVINO included: the
program loads Level Zero's loader (`ze_loader`) and finds the NPU's driver through it, as it does for Intel's GPUs.

## The call

- The matrices are flat `f16[]` arrays, row-major, all three. The NPU computes in `f16`, so arrays of `number` or
  `float` are an error, not narrowed without being asked:
  `npuMatMul's arrays are f16[] (the NPU computes in f16): c is 'f32[]', ...`.
- `m`, `n` and `k` are `int`s of 0 or more, and the arrays at least as long as their matrices: otherwise a
  `RangeError` (`npuMatMul: a has 10 elements, m x k is 12`), as for `gpuMatMul`. A longer array is fine: its start is
  used. With `m` or `n` of 0 nothing is done; with `k` of 0, `c` is zeros (the empty sum).
- The options are written in the call, as `true` or `false`. Both transposes at once is an error. There is no
  `accumulate` (`gpuMatMul`'s): `npuMatMul's options are transposeA and transposeB, not 'accumulate'`.
- `-mm=gc` only, as `gpuMatMul`.
- With no NPU the program stops, saying why: `tslang npu: npuMatMul has no NPU: no NPU (Level Zero finds no NPU
  device)`. There is no fallback to the CPU or the GPU.

## Precision

The inputs are `f16`, and the products are summed in `f16` as well: a value past 65504 is `Infinity`, and a sum's
error grows with `k`. Against sums of the same `f16` inputs in `number`s, on an Intel AI Boost (Core Ultra 9 285K),
the largest error was about 3·10⁻⁴ of the largest `|c|` (k up to 4096). `test/npu/npu_matmul.ts` allows
`0.01 · k / 1024` of the largest `|c|`, plus 0.002.

## How it runs

An NPU does not run kernels: it runs graphs of operations (matrix products, convolutions, activations), which the
compiler inside its driver compiles for it. So `npuMatMul` writes a graph per product shape (`m`, `n`, `k` and the
form): OpenVINO's IR, as text (two `f16` `Parameter`s, a `MatMul`, a `Result`), which the runtime
(`lib/TypeScriptAsyncRuntime/NpuRuntime.c`) gives to Level Zero's graph extension (`ZE_extension_graph`, 1.8 or later),
the interface OpenVINO's own NPU plugin uses.

- **Compiling a shape takes time**: 50 ms for a small product, 0.4 s at 1024³, 1 to 1.5 s at 2048³, 8 to 14 s at
  4096³ on the 285K. The driver does not keep them between runs, so tslang does: a compiled graph is kept for the
  run (16 shapes; the least recently used is dropped), and its native blob on disk, where the next run loads it in
  under a millisecond. The cache is `%LOCALAPPDATA%\tslang\npu-cache` on Windows, `$XDG_CACHE_HOME/tslang/npu-cache`
  or `~/.cache/tslang/npu-cache` elsewhere; `TSLANG_NPU_CACHE=<dir>` puts it elsewhere and `TSLANG_NPU_CACHE=0` keeps
  none. A file's name has the compiler's and the driver's versions, so a driver update compiles again.
- **The arrays are copied** into memory the NPU reads, and `c` back out, for each product.
- **One product at a time**: calls from several threads wait for each other.
- `TSLANG_NPU_VERBOSE=1` prints the NPU, its driver's versions, and for each product whether its graph was compiled or
  loaded, and how long it ran.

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

- Other operations (element-wise ones, convolutions, softmax) and chains of them in one graph, which is where an NPU
  pays most: a graph's inputs read once, its intermediate results kept on the NPU.
- `Float16Array`s, and arrays kept on the NPU between products (as `GpuArray`s are on the GPU): each product copies.
- Other NPUs: AMD's and Qualcomm's have no Level Zero driver (DirectML reaches them on Windows).
- Tests on CI, which has no NPU: `test/npu/CMakeLists.txt` compiles the calls and checks the errors; `npu_matmul.ts`
  runs by hand.
