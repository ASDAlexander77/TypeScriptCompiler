# Array access overhead: own plain-array writes and typed-array element access

Date: 2026-12-08. Issue: GitHub ASDAlexander77/TypeScriptCompiler#1144, items 5 and 6.
Status: design, awaiting approval. Part (a) of two; part (b), alias information so LLVM can hoist and
vectorize array loops, is a separate design that comes after this one.

## Intent

An external user binding a game to tslang found `Float32Array` loops about 2.3x slower than `number[]`, and
`-mm=own` making plain-array loops about 3x slower. The aim of this part is to remove the per-access overhead the
compiler and default library add on top of a plain load/store, without changing any program's behaviour, in every
memory model (gc, rc, none, own), for JIT and exe.

## What was measured (2026-12-08, Release build, Core Ultra 9 285K)

One array, `a[i] = a[i] * 0.5 + 1`, n = 10000, 20000 repetitions (200M element updates), best of 5, ms:

| | rc | own | gc | none | Node 26 |
|---|---|---|---|---|---|
| `Float32Array` | 127 | 108 | 120 | 117 | 75 |
| `number[]` | 67 | **190** | 67 | 69 | 48 |

C reference for the same loop (f32 data, double arithmetic): 66 ms scalar, 30 ms vectorized.

The issue's particle benchmark is bimodal on this machine for its push-grown `number[]`/`f32[]` arrays (the same exe
gives 41 or 202 ms), suspected data placement; its numbers are not used here.

Findings from the optimized LLVM IR:

- **Typed-array cost does not depend on the memory model.** No retain/release is in the loop. Each `ta[i]` reloads
  `count`, the `Shared` handle, the array header pointer, `first` and the data pointer, and selects
  `@__ts_empty_array` when the header is null. `set` additionally carries the plain-array grow-on-write check
  (`if k >= length call .array_grow.<hash>`), which the window check before it has already made dead. The out-of-line
  grow call also forces reloads after it.
- **Own plain-array writes (item 6).** `mlirGenGrowArrayForWrite` ([MLIRGenImpl.h](../../../tslang/lib/TypeScript/MLIRGenImpl.h),
  the `MemoryModelOwn` branch) emits an unconditional `SetLengthOf` marked `ARRAY_GROWS_ONLY` for every `a[i] = v`.
  Its lowering ([LowerToLLVM.cpp](../../../tslang/lib/TypeScript/LowerToLLVM.cpp) `SetLengthOfOpLowering`) runs
  every time: longer-of-two length, capacity check with a realloc path, a variable-size memset (0 bytes when the
  index is inside) and a store of the length. rc/gc/none emit `if (i >= length) call .array_grow` instead.
- No alias metadata is emitted anywhere and none of these loops is vectorized. That is part (b).

## Goals

1. `-mm=own` `number[]` (and every `T[]`) element writes cost what they cost under rc when the index is inside the
   array: the microbenchmark's own `number[]` close to 67 ms.
2. `TypedArray<T>` element reads and writes lose the dead grow check, the grow call and the null-header select:
   expected about 15-25% (proxy: under own, where `set` already has no grow call, a copy of today's TypedArray runs
   90 ms vs 111 ms for the library's), landing near `f32[]` speed (~95 ms).

## Non-goals

- Hoisting the remaining per-access reloads out of loops, and vectorization: part (b).
- Changing TypedArray's layout (`store`, `first`, `count`) or caching a data pointer (option 2, rejected below).
- Node parity in this part.
- The particle benchmark's bimodal timings.

## Anti-goals (a failure even if faster)

- Any change in observable behaviour: out-of-window TypedArray reads still give 0 and writes are still dropped;
  own writes past the end still grow the array exactly as now; a negative index still grows nothing.
- Any change in what the ownership passes see for own array writes.
- Breaking GPU typed-array arguments (`mlirGenTypedArrayView`, gpuBatch), Atomics on typed arrays, `__elementRef`
  users (Stdio, fs), `Uint8ClampedArray`/`Float16Array` (ConvertingTypedArray over a TypedArray).

## Approaches considered

Item 6 had one sensible way:

- **Chosen: a fast path in the lowering.** `SetLengthOfOpLowering`, for `ARRAY_GROWS_ONLY` only, branches on
  `newLength > length` and does nothing else when the index is inside. MLIRGen keeps emitting the same
  unconditional op, so the ownership passes (which read it as a push, `OwnershipFacts.h` `growsOnly`) see exactly
  what they see today.
- Rejected: emitting the op under an `IfOp` in MLIRGen as rc does. The comment in `mlirGenGrowArrayForWrite` says the
  ownership passes rely on the op being unconditional; moving it into a region changes what they analyse.

Typed-array access, three options:

1. **Chosen: a built-in "element inside" access used by the library's `get`/`set`.** The window check stays in the
   library; the element store/load goes through a compiler built-in with no grow path and no null-header select.
   Layout unchanged, so GPU views, Atomics and ownership handling keep working. Leaves the five reloads for part (b),
   whose alias information would hoist them.
2. Rejected: cache the data pointer and count in TypedArray (two loads instead of five). Only safe if the store can
   never be reallocated; today `constructor(data: T[])` keeps the caller's array, so a later `push` on it would leave a
   dangling pointer (the constructor would have to copy, as JavaScript does). The compiler finds typed arrays by field
   name (`typedArrayElementType`, `mlirGenTypedArrayView`), so compiler and library would change together. Higher
   risk, and after part (b) it gains little over option 1.
3. Rejected: the compiler lowers `ta[i]` itself, bypassing the library's get/set (`ClassIndexAccess`). Most code:
   compound assignment (`ta[i] += x`), and the out-of-range read-0 / write-dropped rules rebuilt in the compiler. Same
   result as option 1.

## Design

### Part 1: own grows-only fast path (compiler only)

In `SetLengthOfOpLowering`, when the op has `ARRAY_GROWS_ONLY_ATTR_NAME`:

- Compare the requested length with the current length (signed, as today: a negative index asks for nothing longer).
- Only when it is longer, run today's code: `ensureCapacity`, zero the new slots, store the new length.
- When it is not longer: no capacity check, no memset, no length store.

Ops without the attribute (`arr.length = n`, shrinking, the rc/gc/none `.array_grow` functions) are unchanged.

Builder's care: `layout.headerForUpdate` may materialise a header when the slot holds null (ruling R1: a null header
is an empty array). A null header means length 0, so any non-negative index takes the growing path; the fast path
must not read through a null header. Whether the comparison goes before or after `headerForUpdate` is the builder's
call, as long as behaviour is unchanged.

### Part 2: element-inside built-in (compiler + default library)

Compiler: a built-in that reads or writes element `k` of a `T[]` with no growth and no null-header select, for
callers that have already proved `0 <= k < length`. It lowers to the header's data pointer plus `k` and a plain
load/store. It must:

- be accepted only for element types that own nothing (numbers, booleans: TypedArray's T is always one), and be
  refused with a clear error otherwise, so no ownership release of an old slot value is ever needed;
- be treated by the own passes the way `s.value[i] = v` through a Shared payload is today (an element write, not a
  push; `own_facts::reachesSharedValue` path), and by rc/gc/none as a plain element write;
- stay usable in code the GPU path compiles (TypedArray's get/set are not called inside kernels today, but nothing in
  the built-in may introduce a call).

Its spelling is the builder's call, following existing built-ins the library already uses (`Ref`, `Deref`,
`sizeof<T>()`, `atomicrmw`). A name a program cannot collide with is preferred (compiler helper names use `.x`,
ruling 11-24, but a library-callable built-in may need a reserved `__x`-style name).

Default library (`src/generics/lib.generics.ts`, `class TypedArray<T>`): `get` and `set` keep their window checks and
use the built-in for the element access. Nothing else in the class changes. Other members (`__elementRef`, copy
loops) may adopt it later; not required here.

### Order and PRs

Two PRs, batched per the usual rule:

1. Compiler PR (TypeScriptCompiler): part 1 and the built-in of part 2, plus tests.
2. Default library PR (TypeScriptCompilerDefaultLib): TypedArray get/set using the built-in. Needs the compiler PR's
   build; DL CI must run against it.

## Verification

- Full `ctest -C Release -j 8` and the DL `tests.ps1` in every memory model (each model in its own process), plus
  the GPU tests on this machine.
- New tests:
  - own `number[]` / `f32[]` / class-typed `T[]` writes inside the array, at `length` (grows by one), far past the
    end (grows, zero-filled gap), negative index (no growth), on a null header (empty array);
  - TypedArray read/write inside the window, outside it (read 0, write dropped), through a `subarray` window, and
    for every element type alias (Int8..Float64, Uint8Clamped, Float16);
  - the built-in refused for an element type that owns something (string or class element).
- IR check: the microbenchmark's TypedArray loop contains no `.array_grow` call and no `@__ts_empty_array` select;
  the own `number[]` loop contains no memset/realloc on its inside path.
- Benchmark: the microbenchmark (scratch `micro.ts`, to be committed as a benchmark if the builder sees fit), all four
  models, before/after numbers in the PR descriptions.

## Left to the builder

- The built-in's name and exact MLIR op (a new op or a flag on an existing element op).
- Where the part 1 comparison sits relative to `headerForUpdate`.
- Whether to keep the microbenchmark under `tslang/test` benchmarks.
