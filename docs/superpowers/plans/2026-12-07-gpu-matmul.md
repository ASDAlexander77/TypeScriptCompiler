# gpuMatMul Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `gpuMatMul(c, a, b, m, n, k, options?)` for `float` and `number` on NVIDIA, AMD and Intel GPUs. Its
kernels are generated once from MLIR's `linalg` and checked in as LLVM IR.

**Architecture:**
- A generator script (`tslang/tslang/gpumatmul/generate.cmake`, run by hand) lowers `linalg` matmuls through the
  spike's transform schedule to NVVM LLVM IR.
- It then makes that IR neutral: GPU ids become tslang's own block-builtin stubs, so one checked-in `gpumatmul.ll`
  serves every GPU family.
- MLIRGen turns a `gpuMatMul` call into a snippet kernel. The snippet calls an internal built-in, which becomes the
  stub `__tslang_gpu_matmul|<T>|<form>|<acc>`.
- `prepareDeviceModule` in gpu.cpp replaces that stub with the linked generated function, right after
  `linkMathLibrary`.
- The rest of the launch path is today's: copies, `GpuArray`s, `gpuBatch`, profiling, and block-builtin lowering
  per family.

**Tech Stack:**
- C++ (tslang, LLVM 23.1.6)
- MLIR transform dialect, through `mlir-opt` and `mlir-translate` (the generator only)
- CMake
- TypeScript (tslang tests)
- Python with ctypes (the gate harness)

**Spec:** `docs/superpowers/specs/2026-12-07-gpu-matmul-design.md`

## Global Constraints

- **Phase 1 only:** `float` (f32) and `number` (f64). No f16, no f8.
- **Forms:** `A·B` (`nn`), `A·Bᵀ` (`nt`), `Aᵀ·B` (`tn`). Both transposes at once is a compile error.
- **Build:** the tslang build and CI never need `mlir-opt`. Only regenerating `gpumatmul.ll` does.
- **No vendor libraries:** no cuBLAS, rocBLAS or oneMKL, and no GPU SDK needed (docs/gpu.md's promise), on AMD too.
- **FMA:** fused multiply-add is allowed for this built-in only.
- **Tolerance:** tests compare to a relative tolerance: f32 about 1e-5 x k, f64 about 1e-12 x k.
- **Speed (RTX 5080, f32):** at least 12 TFLOPS at 4096³ and at least 8 at 1024³. Measured as kernel time from
  `TSLANG_GPU_PROFILE`, with operands in `GpuArray`s, warm.
- **Memory model:** `-mm=gc` only, as `gpuLaunch`.
- **Arrays:** flat and row-major. Each is a `T[]`, a `Float32Array`/`Float64Array`, or a `GpuArray<T>`, with the same
  `T` for all three.
- **Lengths:** an array shorter than its matrix stops the program, naming the array and its length. A longer one is
  fine.
- **Zero sizes:** m or n of 0 does nothing. With k = 0, `accumulate: false` makes c zeros (the empty sum);
  `accumulate: true` leaves c as it is.
- **Commits:** never commit `TSLANG_ISSUES.md`, `tag.bat` or `examples/` (user work in progress). Stage whole files
  only.

## Review Focus

1. **Size products past 2³¹** (m·k, k·n or m·n): the length checks must not wrap.
   - Expected: the checks compute the products as `number` (exact to 2⁵³), and the generated kernel indexes with
     i64.
   - Test: `gpu_matmul_short.ts` (Task 3) with m = k = 65536 and a 10-element a prints `m x k is 4294967296`.
2. **c the same array as a or b** (`gpuMatMul(a, a, b, ...)`): some tiles read a while others write it.
   - Expected: a compile error when the same variable is given for c and for a or b.
   - Test: an error test (Task 2).
   - My call: a run-time alias check of views is out of phase 1.
3. **Copies of plain arrays:** a `float[]` c must come back from the GPU, and a and b must not (they are only
   read).
   - Expected: c's launch kind lacks 0x10000; a's and b's have it.
   - Test: a kinds regex (Task 2).
4. **A zero dimension:**
   - m = 0 or n = 0 launches nothing.
   - k = 0 with `accumulate: false` zeroes c; with `accumulate: true` it leaves c.
   - Test: the hardware test (Task 3).
5. **Options not written in the call**, e.g. `const o = { transposeA: true }; gpuMatMul(..., o)`, or a value that is
   not a constant.
   - Expected: a compile error.
   - Test: an error test (Task 2).

---

### Task 0: A GPU-capable local build

**Why a separate build:**
- The main checkout's `3rdParty\llvm\x64\release` (LLVM 23.1.6) has no NVPTX, AMDGPU or SPIRV backend. The GPU
  compile tests (`if ("NVPTX" IN_LIST LLVM_TARGETS_TO_BUILD)`) are skipped there.
- `.claude\worktrees\gpu-nvvm\3rdParty\llvm\x64\release` is the same version, built with
  `AArch64;ARM;X86;BPF;WebAssembly;RISCV;NVPTX;AMDGPU;SPIRV`.
- The main 3rdParty has `mlir-opt.exe`; the worktree's does not.
- So the generator uses the main tools, and the tslang used for tests is built in its own build dir against the
  worktree's LLVM.

No source changes and nothing to commit.

**Files:** none in git. The build dir is `I:\TypeScriptCompiler\__build\tslang-gpu\windows-msbuild-2026-release`.

**Interfaces:**
- Produces: `$TSG` = `I:\TypeScriptCompiler\__build\tslang-gpu\windows-msbuild-2026-release`.
  - It holds `bin\Release\tslang.exe`, built with the GPU backends.
  - Later tasks run ctest there with `-C Release`.

- [ ] **Step 1: Configure**

  Run (in `$TSG`):
  `cmake I:\TypeScriptCompiler\tslang -G "Visual Studio 18 2026" -A x64 -T host=x64 -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR=I:\TypeScriptCompiler\.claude\worktrees\gpu-nvvm\3rdParty\llvm\x64\release\lib\cmake\mlir -DClang_DIR=I:\TypeScriptCompiler\.claude\worktrees\gpu-nvvm\3rdParty\llvm\x64\release\lib\cmake\clang`

  Expected: the output prints `MLIR_DIR is I:/TypeScriptCompiler/.claude/worktrees/gpu-nvvm/...`, and generation
  succeeds.

- [ ] **Step 2: Build and list the GPU tests**

  Run: `cmake --build . --config Release --target ALL_BUILD -- /m:8`, then `ctest -C Release -N -R test-gpu-`

  Expected: the build succeeds. The list holds the `test-gpu-compile-*` and `test-gpu-error-*` tests (several
  dozen), not zero.

- [ ] **Step 3: Baseline**

  Run: `ctest -C Release -R test-gpu- -j 8 --timeout 300` (in the background, with a time limit)

  Expected:
  - All pass. Write the count in the ledger as the baseline.
  - Record any failures as pre-existing.

---

### Task 1: The generator and the gate

This is a standalone gate: the generator and a harness, with no tslang change. It answers what the spike did not
prove, and it fixes the interface the later tasks use.

The spike sources (`mm2.mlir`, `lower.ps1`, `harness.py`) are in
`C:\Users\duzha\AppData\Local\Temp\claude\s\011687158264\scratchpad\linalg\`. If they are gone, the recipe in memory
note `linalg-gpu-spike-1207` is the source.

**Files:** all are created in `tslang/tslang/gpumatmul/`.

| File | Contents |
|---|---|
| `matmul.mlir.in` | the linalg functions, with `@T@` for the element type |
| `schedule.mlir` | the transform sequences |
| `wrapper.ll.in` | the fixed-signature wrappers (decision 1) |
| `generate.cmake` | the generator |
| `gpumatmul.ll` | the generated output, checked in |
| `check.py` | the gate harness, kept for regenerations |

**Interfaces:**
- Produces: twelve functions in `gpumatmul.ll`, its only non-internal ones:
  `void @tslang_gpumm_<f32|f64>_<nn|nt|tn>[_acc](ptr %C, ptr readonly nocapture %A, ptr readonly nocapture %B, i32 %m, i32 %n, i32 %k)`.
  - With `_acc`, C += the product. Without it, C = the product, and C's old contents are never read.
  - Each is a plain device function.
  - It is called by every thread of a block of 8 x 8 threads (x fastest), on a grid of `ceil(n / 64)` x
    `ceil(m / 64)` blocks. Block x runs over C's columns and block y over its rows.
  - One thread computes up to 8 x 8 of C.
  - Step 4 reads the real id mapping off the generated IR. Fix this line if it differs.
- Produces: GPU ids only as calls of tslang's stubs: `i32 @__tslang_gpu_thread_index()`,
  `i32 @"__tslang_gpu_thread_index|1"`, `i32 @__tslang_gpu_block_index()`, `i32 @"__tslang_gpu_block_index|1"`.
  - These are gpu.cpp's THREAD_INDEX_STUB and BLOCK_INDEX_STUB; `|1` is y.
  - No `llvm.nvvm.*`, no `ptx_kernel`, no `nvvm.annotations`, no target triple, no data layout.
  - Multiply-adds are `llvm.fma.*` (or `llvm.fmuladd.*`) calls.
- Produces: the generator command:
  `cmake -DMLIR_BIN=I:/TypeScriptCompiler/3rdParty/llvm/x64/release/bin -P tslang/tslang/gpumatmul/generate.cmake`.

This task makes five decisions. Record each in the ledger as a Ruling:

1. **Dynamic sizes.**
   - `use-bare-ptr-memref-call-conv` takes static shapes only. Check this by running it on `memref<?x?xf32>`.
   - So the kernels take `memref<?x?xT>` with full descriptors.
   - `wrapper.ll.in` holds, per function, a wrapper with the fixed signature above. It builds the descriptors and
     calls the converted kernel body. Each matrix's descriptor is `ptr, ptr, 0, rows, cols, cols, 1`, with the sizes
     sign-extended to i64.
   - The kernel body is made `internal`, with a plain calling convention.
2. **Partial tiles.**
   - Use masked vectorization of the thread tile (`transform.structured.vectorize` with vector sizes).
   - Fallback (the spec's "Left to the builder"): an interior kernel for full 64 x 64 tiles plus an edge kernel
     without vectors, with the wrapper picking by block. Use it if the masked kernel fails, does not come out neutral,
     or is slower than 8 TFLOPS at 1024.
3. **Non-accumulate.**
   - A `linalg.fill` of 0, fused into the thread tile's forall (`fuse_into_containing_op`), so C is never read.
   - The `_acc` variants have no fill.
4. **Transposed forms.** `nt` and `tn` are `linalg.matmul` with `indexing_maps` (or `linalg.generic`), not the named
   transpose ops, which this LLVM may lack.
5. **One file for every family.**
   - Lower through NVVM, then rewrite with `string(REGEX REPLACE)` in `generate.cmake`:
     - `@llvm.nvvm.read.ptx.sreg.tid.x/y` → the thread stubs;
     - `ctaid.x/y` → the block stubs;
     - remove `ptx_kernel` and `nvvm.annotations`;
     - drop the triple and the data layout.
   - This is my call, and it departs from the spec's `gpumatmul.<family>.ll`. gpu.cpp's own `lowerBlockBuiltins`
     lowers the one neutral file per family, since it is linked before that pass runs (as gpumath.ll is).
   - So the Intel and AMD paths need no lowering of their own, and AMD gets no `__ockl_*` calls (from the ROCm device
     library).
   - Fallback: per-family files, as the spec says, if `llvm.nvvm.*` calls remain that no stub covers.

- [ ] **Step 1: Write `check.py`**

  It extends the spike's `harness.py` (ctypes over `nvcuda.dll`).
  - **Input:** PTX made by `llc -march=nvptx64 -mcpu=sm_120` from a test module. The test module defines a
    `ptx_kernel` per function, calling it, and defines the four stubs through `llvm.nvvm.read.ptx.sreg.*`.
  - **`check.py <ptx> <fn> <m> <n> <k> <acc>`:**
    - Before the launch, C is filled with 12345.0 for `acc = 0` (proving C is not read), or with known values for
      `acc = 1`.
    - One launch.
    - Compares every element of C against a CPU loop, at f32 1e-5·k and f64 1e-12·k. It uses numpy if present,
      otherwise sampled rows.
    - Exits with 0 only when every compared element passes.
  - **`check.py time <ptx> <fn> <n> <reps>`:** prints TFLOPS.
  - The spike's `llc` is `I:\TypeScriptCompiler\__build\llvm-nvptx-llc`. The `$TSG` LLVM has no `llc.exe`.

- [ ] **Step 2: See it catch a kernel that reads C**

  Run: `check.py` on the spike's static 1024 kernel (through a test module), once with `acc = 1` and once with
  `acc = 0`.

  Expected:
  - PASS with `acc = 1`.
  - FAIL with `acc = 0`: the spike's kernel accumulates into the 12345s.

- [ ] **Step 3: Write the sources and `generate.cmake`, then generate**

  Run: the generator command from Interfaces.

  Expected:
  - `gpumatmul.ll` is written.
  - `Select-String 'llvm\.nvvm|ptx_kernel|nvvm\.annotations|target triple'` finds nothing in it.
  - `define void @tslang_gpumm_` appears 12 times.

- [ ] **Step 4: Gate: correctness**

  Run: `check.py` on all 12 functions at six sizes, m x n x k = 1x1x1, 7x5x3, 64x64x64, 65x63x129, 300x96x37 and
  1024³, with `acc` matching the function.

  Expected:
  - All 72 pass.
  - Read the block mapping from the IR, and fix the Interfaces line if it differs.

- [ ] **Step 5: Gate: speed and FMA**

  Run: `check.py time ... tslang_gpumm_f32_nn 1024 50` and `... 4096 10`, then `Select-String 'fma\.rn\.f32'` on the
  PTX.

  Expected:
  - At least 8 TFLOPS at 1024 and at least 12 at 4096.
  - `fma.rn.f32` is present.
  - If the speed falls short, try decision 2's fallback first. Write the numbers in the ledger either way.

- [ ] **Step 6: Gate: reproducible**

  Run: the generator again, then `git diff --stat tslang/tslang/gpumatmul/gpumatmul.ll` (after `git add` from Step 7,
  or against a copy).

  Expected: no change.

- [ ] **Step 7: Commit**

  ```
  git add tslang/tslang/gpumatmul/matmul.mlir.in tslang/tslang/gpumatmul/schedule.mlir tslang/tslang/gpumatmul/wrapper.ll.in tslang/tslang/gpumatmul/generate.cmake tslang/tslang/gpumatmul/gpumatmul.ll tslang/tslang/gpumatmul/check.py
  git commit -m "gpuMatMul: generated linalg kernels (f32/f64, nn/nt/tn), neutral LLVM IR"
  ```

---

### Task 2: `gpuMatMul` end to end: MLIRGen, the stub, the link

**Files:**
- Modify: `tslang/tslang/CMakeLists.txt:110-122`. Add a second embed, as `TSLANG_GPUMATH_IR` does.
- Modify: `tslang/tslang/gpumath/embed.cmake`, only if it hard-codes the `gpumathIr` name; then add a NAME argument.
- Modify: `tslang/tslang/gpu.cpp`:
  - `isBlockBuiltin` (~264);
  - beside `linkMathLibrary` (~1338) and its call (~4832, in `prepareDeviceModule`);
  - `mayWriteElements` (~1478);
  - the "what" texts (~6248 and ~6345).
- Modify: `tslang/lib/TypeScript/MLIRGenAccessCall.cpp`:
  - the `gpuMatMul` dispatch, where the callback built-ins (`mlirGenGpuCallbackBuiltin`) see the `CallExpression`;
  - the `.gpuMatMulCall` dispatch, beside `.gpuBack` (~2374);
  - the snippet source, beside `gpuScanSortSource` (~3823).
- Modify: `tslang/lib/TypeScript/MLIRGenImpl.h` (declarations).
- Modify: `tslang/include/TypeScript/MLIRLogic/MLIRCodeLogic.h:424,435`: the built-in name tables, beside `gpuScan`.
- Modify: `tslang/lib/TypeScript/MLIRGenModule.cpp:1493`: the GPU built-in names list.
- Create: in `tslang/test/gpu/compile/`, `matmul.ts`, `matmul_f64.ts`, and `matmul_err_<name>.ts` (one per error).
- Modify: `tslang/test/gpu/CMakeLists.txt`.

**Interfaces:**
- Consumes: Task 1's function names and signature.
- Produces (MLIRGen):
  - `ValueOrLogicalResult MLIRGenImpl::mlirGenGpuMatMul(mlir::Location, CallExpression, const GenContext &)`. It
    checks the call, then calls `mlirGenGpuSnippet` with the source below. Holes `__hole0..2` are c, a and b, and
    `__T` is the element type.
  - The internal built-in `.gpuMatMulCall(c, a, b, m, n, k, form, accumulate)`, written `__gpuMatMulCall` in the
    snippet. `form` is a string literal and `accumulate` a 0/1 literal.
  - It emits a call of a private `mlir_ts::FuncOp` stub, declared as `mlirGenGpuBlockBuiltin`'s `stub` lambda
    declares one. Its name is `__tslang_gpu_matmul|<f32|f64>|<form>|<0|1>`, and it takes `(T[], T[], T[], int, int,
    int)`, returning nothing.
- Produces (gpu.cpp):
  - `#define MATMUL_STUB_PREFIX "__tslang_gpu_matmul|"`.
  - `GPUMATMUL_PREFIX` is `".gpumm."`, a compiler-made prefix as `GPUMATH_PREFIX` is.
  - `isBlockBuiltin` is true for its names, so the CPU side stops at the stub and the kernel-subset check (~4931)
    passes it. The "what" text is `gpuMatMul()`.
  - `llvm::Error linkMatMulLibrary(llvm::Module &device)`, called right after `linkMathLibrary` in
    `prepareDeviceModule`:
    - Each stub call becomes a call of `GPUMATMUL_PREFIX "tslang_gpumm_<T>_<form>[_acc]"`, passing each header's data
      pointer (a kernel's array parameter is a header `{ ptr data, i64 length, i64 capacity }`; load field 0).
    - It then links the embedded module `LinkOnlyNeeded`, making its non-entry functions internal, as
      `linkMathLibrary` does.
    - A stub name that does not parse gives `makeError("bad gpuMatMul stub " + name)`.
  - `mayWriteElements`: a call at the Elements level whose argument is `readonly` (`call->onlyReadsMemory(argNo)`)
    counts as a read.

The snippet (one per T, form and accumulate):

```ts
@kernel({ block: [8, 8] })
function __gpu_matmul_T_F_ACC(__x: int, __y: int, __c: T[], __a: T[], __b: T[], __m: int, __n: int, __k: int) {
    __gpuMatMulCall(__c, __a, __b, __m, __n, __k, "F", ACC);
}
```

At the call site, the snippet:
- checks the three lengths (products as `number`);
- when m > 0 and n > 0, runs
  `gpuLaunch(__gpu_matmul_T_F_ACC, [((__n + 63) >> 6) * 8, ((__m + 63) >> 6) * 8], c, a, b, m, n, k)`.

Typed arrays and `GpuArray`s go through unchanged; the launch path handles them as it does for `gpuLaunch`.

**Compile errors** (exact text; each has its own error test):

| Case | Message |
|---|---|
| mixed types | `gpuMatMul's arrays are all float or all number: c is '<type>', a is '<type>', b is '<type>'` |
| both transposes | `gpuMatMul takes transposeA or transposeB, not both` |
| options not literal | `gpuMatMul's options are written in the call, with constant values` |
| c is a or b | `gpuMatMul's c must not be a or b` |
| other memory model | `gpuMatMul is supported under the default memory model (-mm=gc) only` |
| argument count | `gpuMatMul(c, a, b, m, n, k, options?) takes 6 or 7 arguments` |

**Run-time stop** (in the snippet): `gpuMatMul: a has <length> elements, m x k is <m*k>`, and likewise for b
(`k x n`) and c (`m x n`).

- [ ] **Step 1: Write the failing tests**

  Compile tests:
  - `compile/matmul.ts`: f32, all three forms, `accumulate` both ways, and a `GpuArray` and a `Float32Array` once
    each.
  - `compile/matmul_f64.ts`: the f64 version.

  Registration:

  | Test | Flags | PASS regex |
  |---|---|---|
  | `test-gpu-compile-matmul-nvidia` | `--gpu-arch=sm_75` | `\.entry [^(]*gpu_matmul_float_nn_0[^(]*\(.*fma\.rn\.f32` (the snippet renames `__x` to `.x` and adds the call's place, so only the core of the name is pinned) |
  | `test-gpu-compile-matmul-f64-nvidia` | `--gpu-arch=sm_75` | `fma\.rn\.f64` |
  | `test-gpu-compile-matmul-amd` | `--gpu-arch=gfx1100` | the image entry `c"gfx1100\\00"`, as the existing AMD test (line ~103) |
  | `test-gpu-compile-matmul-intel` | `--gpu-arch=intel` | the image entry `c"intel\\00"`, as line ~76; plus `spirv-val` through a fixture when it is found |
  | `test-gpu-compile-matmul-kinds` | `--gpu-arch=sm_75` | the launch kinds `i32 4, i32 65540, i32 65540` (c, a, b: only c without 0x10000), and for f64 `i32 8, i32 65544, i32 65544` |

  - Every test has FAIL `${gpu_fail_pattern}`.
  - The error tests go in the `gpu_error_*` foreach, one per message above.

- [ ] **Step 2: Run them**

  Run (in `$TSG`): `ctest -C Release -R "test-gpu-(compile|error)-matmul" --output-on-failure`

  Expected: all FAIL, because `gpuMatMul` is unknown.

- [ ] **Step 3: Implement the embed, `linkMatMulLibrary`, the `isBlockBuiltin` entry and the `mayWriteElements` rule**

- [ ] **Step 4: Implement `mlirGenGpuMatMul`, `.gpuMatMulCall` and the dispatch and name tables**

- [ ] **Step 5: Run them**

  Run: `cmake --build $TSG --config Release --target tslang -- /m:8`, then the same ctest.

  Expected: all PASS. If the kinds test shows a's kind as `i32 4`, the `mayWriteElements` rule is not taking effect.
  Fix it and rerun.

- [ ] **Step 6: Run the GPU suite**

  Run: `ctest -C Release -R test-gpu- -j 8 --timeout 300`

  Expected: Task 0's baseline plus the new tests, all PASS.

- [ ] **Step 7: Commit**

  ```
  git add tslang/tslang/CMakeLists.txt tslang/tslang/gpu.cpp tslang/tslang/gpumath/embed.cmake tslang/lib/TypeScript/MLIRGenAccessCall.cpp tslang/lib/TypeScript/MLIRGenImpl.h tslang/include/TypeScript/MLIRLogic/MLIRCodeLogic.h tslang/lib/TypeScript/MLIRGenModule.cpp tslang/test/gpu/CMakeLists.txt tslang/test/gpu/compile/matmul*.ts
  git commit -m "gpuMatMul: the built-in, its snippet kernel and the linked generated kernels"
  ```

  (Leave `embed.cmake` out of the `add` if it was not changed.)

---

### Task 3: Hardware tests, docs and speed

**Files:**
- Create: `tslang/test/gpu/gpu_matmul.ts`. It is run by hand, as `gpu_scan_sort.ts` is: its header comment says how,
  and it prints `matmul: ok`.
- Create: `tslang/test/gpu/gpu_matmul_short.ts`, for Review Focus 1. It prints the stop message.
- Create: `tslang/test/gpu/gpu_matmul_bench.ts`, which prints TFLOPS per size and type.
- Modify: `docs/gpu.md`: a `gpuMatMul` section beside `gpuScan`/`gpuSort`, with the API, the forms, `accumulate`, the
  FMA and tolerance note, and the speed table.

- [ ] **Step 1: Write `gpu_matmul.ts` and `gpu_matmul_short.ts`**

  `gpu_matmul.ts` covers:
  - every form x f32/f64 x accumulate, at 1x1x1, 7x5x3, 64³, 65x63x129, 300x96x37 and 1024³;
  - `GpuArray`s and `Float32Array`;
  - inside `gpuBatch`: two products chained, where the first's c is the second's a;
  - m = 0, n = 0, and k = 0 with both accumulate values (Review Focus 4).

  Each result is checked against a CPU loop at the Global Constraints' tolerance. The test prints the first mismatch
  and exits with 1.

  `gpu_matmul_short.ts`: m = k = 65536, a has 10 elements.

- [ ] **Step 2: Run on the RTX 5080 and the Intel iGPU**

  Run: `$TSG\bin\Release\tslang.exe --emit=jit tslang/test/gpu/gpu_matmul.ts`. Then run it again with the iGPU picked
  (docs/gpu.md's device selection), and run `gpu_matmul_short.ts` once.

  Expected:
  - `matmul: ok` on both GPUs.
  - The short test stops with `gpuMatMul: a has 10 elements, m x k is 4294967296`.
  - Set the f64 tolerance from the worst error observed, and record it in the ledger.

- [ ] **Step 3: Run on asd-pc2 (RX 7900 XTX)**

  Run: over ssh (`-ExecutionPolicy Bypass`), with that machine's tslang built from this branch.

  Expected: `matmul: ok`.

- [ ] **Step 4: Speed**

  Run: `gpu_matmul_bench.ts` with `TSLANG_GPU_PROFILE=1`, at 1024³ and 4096³, f32 and f64.

  Expected:
  - f32 reaches at least 8 TFLOPS at 1024³ and at least 12 at 4096³ (the kernel column).
  - Record the table, with the spike's and cuBLAS's numbers, for the docs and the PR.

- [ ] **Step 5: Docs**

  Write the docs/gpu.md section. Say that results may differ from a CPU loop in the last bits (fused multiply-add,
  summation order), and between GPU families.

- [ ] **Step 6: Commit**

  ```
  git add tslang/test/gpu/gpu_matmul.ts tslang/test/gpu/gpu_matmul_short.ts tslang/test/gpu/gpu_matmul_bench.ts docs/gpu.md
  git commit -m "gpuMatMul: hardware tests, benchmark and docs"
  ```
