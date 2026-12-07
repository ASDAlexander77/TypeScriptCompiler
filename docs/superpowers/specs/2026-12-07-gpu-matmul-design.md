# `gpuMatMul`: matrix products on the GPU from build-time linalg kernels

Status: design, 2026-12-07. Approach A chosen by the user.

## Why

`gpuMatMul` is for LLMs and reinforcement learning written in tslang. Example:
`I:\TinyLLM_playground\main.ts` trains a small transformer on the CPU. Its forward pass is `matmul(a, b)`, and its
backward pass is `matmul` with `transpose(...)`. RL policy and value networks have the same pattern, at smaller
sizes and in many small batches.

A matrix product written as a tslang kernel is slow on the GPU. The 2026-12-07 spike measured it on an RTX 5080, in
FP32 TFLOPS:

| Kernel | n = 1024 | n = 4096 |
|---|---|---|
| tslang 16 x 16 shared-memory kernel (docs/gpu.md) | 2.9 | 3.0 |
| tslang kernel, 8 x 8 of C per thread | 1.0 | 1.2 |
| MLIR `linalg.matmul`, tiled with the transform dialect | 14.1 | 19.7 |
| cuBLAS Sgemm (no TF32) | 26.9 | 42.1 |

The linalg kernel: blocks of 64 x 64 of C, 8 x 8 threads, each computing 8 x 8 of C in registers, k in steps of 16,
vectorized loads. Spike files: `scratchpad\linalg\` (mm2.mlir, lower.ps1, harness.py); memory note
`linalg-gpu-spike-1207`.

## Goals

- `gpuMatMul` built in, as `gpuScan` and `gpuSort` are, on NVIDIA, AMD and Intel GPUs.
- The products a forward and a backward pass need: `A·B`, `A·Bᵀ`, `Aᵀ·B`. No transpose copy.
- Any sizes, not only multiples of the tile: widths like 96 or 300, batches of 1 or 32.
- Element types, in phases:
  1. `float` (f32) and `number` (f64), on every GPU.
  2. f16 (`Float16Array` / `f16[]`), on tensor cores: NVIDIA sm_80+ first, then AMD WMMA (RDNA3+). Elsewhere, the
     phase-1 kernel loading f16.
- Phase 1 speed on the RTX 5080: f32 at least 12 TFLOPS at 4096 x 4096 x 4096 and at least 8 at 1024. f64 is
  limited by the GPU (1/64 of f32 on GeForce cards); its goal is correctness. Measured as the kernel's own time
  (`TSLANG_GPU_PROFILE`'s `kernel` column), with operands in `GpuArray`s, warm (after the driver's first compile).
  Copies are the launch path's cost, not the kernel's: a plain `float[]` call at 4096 copies about 256 MB per
  product, which takes longer than the product itself. (My call: the copies are the same for every launch and
  already measured on their own.)

## Non-goals

- Linking MLIR's linalg, transform or bufferization libraries into tslang. The kernels are made when the generator
  is run, not when a program compiles.
- Calling cuBLAS, rocBLAS or oneMKL. docs/gpu.md promises that no GPU SDK is needed.
- `number[][]` (rows as arrays). The arrays are flat and row-major, as everywhere else on the GPU.
- Batched products in one call, fused bias or activation, convolutions. Later, on the same machinery.
- f8 (E4M3 / E5M2): set aside by the user (2026-12-07). tslang has no f8 type; it would need its own design.

## Anti-goals

- A tslang build or CI that needs `mlir-opt`. Only regenerating the kernels needs the MLIR tools.
- Results that differ between GPUs beyond rounding. Every product is a sum of products, in f32 or f64 (f16 sums in
  f32). The kernels **fuse multiply-add** (user decision, 2026-12-07): one rounding per step instead of two, as the
  spike's kernel did. This departs from the rest of tslang's GPU code (gpumath's `-ffp-contract=off`, tslang
  kernels' separate `mul.rn`/`add.rn`) for this built-in only: results do not match a CPU loop bit for bit and may
  differ in the last bits between GPU families. Tests compare to a tolerance; docs/gpu.md says so.

## Approaches

- **A, chosen: checked-in generated kernels, as `gpumath.ll`.** A generator script runs `mlir-opt` and
  `mlir-translate` and writes LLVM IR per GPU family, element type and product form. The IR is checked in and
  embedded in tslang. `gpu.cpp` links it into the device module, as `linkMathLibrary` links `gpumath.ll`, and
  compiles it with the rest of the kernel. The tslang build is unchanged. A regeneration is a deliberate, reviewed
  change.
- B: the same script run in every tslang build. No generated files in git, but every build depends on `mlir-opt`
  from the MLIR package, and a transform that breaks on a new LLVM breaks the build.
- C: linalg linked into tslang, kernels made when a program compiles. A bigger exe, a much bigger change, and sizes
  are rarely known at compile time.

## The API

```ts
gpuMatMul(c, a, b, m, n, k);                                  // c = a · b
gpuMatMul(c, a, b, m, n, k, { transposeB: true });            // c = a · bᵀ
gpuMatMul(c, a, b, m, n, k, { transposeA: true });            // c = aᵀ · b
gpuMatMul(c, a, b, m, n, k, { accumulate: true });            // c += a · b (gradients summed over a batch)
```

- `c` is m x n. `a` is m x k (k x m when `transposeA`). `b` is k x n (n x k when `transposeB`). All three are
  flat and row-major.
- Each array is a `T[]`, a typed array of `T` (`Float32Array`, `Float64Array`) or a `GpuArray<T>`, for `T` =
  `float` or `number`. The three have the same `T`, except in phase 2, where `c` is `float` and `a` and `b` are f16
  (`f16[]`, `Float16Array`). Typed arrays reach the GPU as views (gpu.cpp's view stubs), whose data pointer comes
  from elsewhere than an array's header: the stub takes the operands in whatever form the launch path gives a
  kernel, so typed arrays need no stub of their own. (My call: phase 2 is written in terms of `Float16Array`, so
  phase 1 takes typed arrays from the start.)
- `m`, `n`, `k` are `int`s, each at least 0 (0 does nothing). An array shorter than its matrix stops the program,
  saying which and its length. A longer one is fine (a view of its start).
- The options object is written in the call: its values must be constants, since they pick the kernel. Both
  transposes at once is an error (not needed for training; `(aᵀbᵀ)ᵀ = b·a`).
- It works inside `gpuBatch`, and copies `T[]`s in and `c` back as a launch does. A `GpuArray` is not copied.
- `-mm=gc`, as `gpuLaunch`.

## How it works

1. **The generator** (`tslang/tslang/gpumatmul/generate.cmake`, run by hand like gpumath's):
   - Sources: a linalg function per form. `linalg.matmul` and its transposed forms on dynamic-shaped tensors, with
     the element type substituted. Plus the spike's transform script: tile to blocks, then threads, then k; vectorize
     with masks for partial tiles; hoist; bufferize; map to GPU blocks and threads; lower the vectors.
   - Lowering per family:
     - NVIDIA: `convert-gpu-to-nvvm`;
     - AMD: `convert-gpu-to-rocdl`;
     - Intel: `convert-gpu-to-llvm-spv`.
     Bare-pointer memrefs, constants sunk into the kernel, then `mlir-translate --mlir-to-llvmir`.
   - Output: `gpumatmul.<family>.ll`, one module per family holding every element type x form. Functions are named
     `tslang_gpumm_<f32|f64>_<nn|nt|tn>(ptr C, ptr A, ptr B, i32 m, i32 n, i32 k, i32 accumulate)`. Each is made a
     plain device function (not a kernel entry), reading its block and thread ids itself.
   - Then a check: each function compiles with the matching backend.
2. **MLIRGen** turns `gpuMatMul(...)` into a snippet kernel, as `gpuScan`'s are (`mlirGenGpuSnippet`):
   `@kernel({ block: [8, 8] })`, launched on a grid of `[ceil(n / 64) * 8, ceil(m / 64) * 8]`. It checks the lengths
   and calls a stub `__tslang_gpu_matmul|<type>|<form>(c, a, b, m, n, k, accumulate)` once per thread.
3. **gpu.cpp** replaces each stub call with a call of the generated function, passing the arrays' data pointers out
   of their headers, and links the family's module in (only the functions used, under names of their own, as
   `linkMathLibrary` does). The block and grid are the generated kernel's own (64 x 64 of C per block of 8 x 8
   threads); the snippet's shape matches it by construction.
4. The rest is today's launch path: copies, `GpuArray`s, `gpuBatch`, profiling, faults.

The block (64 x 64, 8 x 8 threads) is fixed per element type for phase 1. A shape tuned for small matrices (RL
batches) can come later as a second generated variant picked by size.

## Testing

- `tslang/test/gpu/gpu_matmul.ts`: every form, f32 and f64. Sizes 1 x 1 x 1, 7 x 5 x 3, 64 x 64 x 64,
  65 x 63 x 129, 300 x 96 x 37, and 1024 cubed. `accumulate`, `GpuArray`s, inside `gpuBatch`, and m, n or k of 0.
  Results are checked against a CPU loop, to a relative tolerance for summation order and fused multiply-add (f32:
  about 1e-5 x k; f64: about 1e-12 x k, to be confirmed on the first runs).
- Errors: a short array, mixed element types, both transposes, non-constant options.
- Hardware: the RTX 5080 (here), the Intel iGPU (here), the RX 7900 XTX on asd-pc2.
- Speed, reported in the PR: 1024 and 4096 cubed, f32 and f64, against the spike's numbers and cuBLAS.
- The generator is reproducible: rerunning it on the same LLVM writes the same files.

## Left to the builder

- The exact transform script for dynamic sizes with masked vectorization. If masked partial tiles are slow or fail
  on a family, fall back to an interior kernel plus a simple edge kernel.
- How the Intel (SPIR-V) path carries MLIR's GPU ids. If `convert-gpu-to-llvm-spv` output does not fit gpu.cpp's
  SPIR-V module conventions (generic pointers, `toGenericPointers`), Intel may first get the f32 kernel lowered by
  gpu.cpp's own path: a tslang snippet with the same tiling.
- Where the MLIR tools for regeneration come from: the MLIR package's `mlir-opt` and `mlir-translate` are enough,
  since no NVPTX or AMDGPU backend is needed to write LLVM IR.
- The phase 2 design (tensor-core schedules): a separate document when phase 1 is done.
