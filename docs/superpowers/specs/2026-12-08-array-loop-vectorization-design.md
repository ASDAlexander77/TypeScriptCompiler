# Array loops that LLVM can vectorize (GitHub #1144 items 5 and 6, part b)

Date: 2026-12-08. Status: draft for approval.
Follows `2026-12-08-array-access-overhead-design.md` (part a, merged as #1154 and DefaultLib #135).

## Intent

A game-binding user (#1144) found that tslang array loops are slower than Node's. Part (a) removed the
per-access overhead: `Float32Array` loops went from 108–127 ms to 86–89 ms in every memory model, and
`-mm=own` `number[]` loops went from 190 to 72 ms. The remaining gap is vectorization. The same loop
in C takes about 66 ms one element at a time and about 30 ms vectorized. LLVM's loop vectorizer
already runs in tslang's pipeline and vectorizes plain integer loops, but it vectorizes no array loop
today. Part (b) makes the common array loops vectorizable, so tslang can reach C speed on them,
without changing what any program computes.

## What blocks vectorization today (measured 2026-12-08)

Kernels: `vec.ts` (`sumNum`, `scaleNum`, `addNum`, `addLen`, `scaleF32`, `sumF32`, `addF32arr`). IR
built with `--opt --emit=llvm`, rc and gc.

1. **Reloads, because there is no alias information.** No access carries TBAA or scope metadata.
   A `double` or `float` store to array data may, as far as LLVM knows, overwrite the array header
   (data pointer, length) or an object field (`TypedArray.store`, `Shared.value`, `first`,
   `count`). So all of these are reloaded every iteration.
2. **The grow check inside `number[]` write loops.** `a[i] = v` compares `i` with the length and,
   past the end, calls `.array_grow.<hash>` (rc, gc and none). Under own it runs the inline grows-only
   path from part (a). That path writes the header, so the length is never loop-invariant while it
   stays in the loop.
3. **The window check in `TypedArray.get/set`.** A read outside `[0, count)` gives 0 and a write
   does nothing. The store becomes conditional. Without AVX2 masked stores (and AOT builds target
   baseline x86-64 unless `-mcpu` is given), a conditional store does not vectorize.
4. **Reductions** (`s += a[i]`): only reassociation would let them vectorize. Ruled out below.

Hand-edited IR spikes confirmed the fix for each blocker:

- `number[]`: checking `n <= a.length` before the loop and using `__storeInside`/`__loadInside`
  inside it removes the grow call. The loop still reloads the data pointer every iteration. With two
  tags added by hand, "array header" on the pointer load and "array element" on the `double`
  load/store, it vectorizes; without them it does not.
- Window check: a loop with an invariant `count` and `if (i < count) store` does not vectorize at
  `default<O2>`. It vectorizes after LLVM's `irce` pass runs first.

## Goals

- **G1.** Element-wise loops over `number[]`, `f32[]` / `int[]` / other numeric arrays, and the
  typed arrays (`Float32Array`, `Float64Array`, `Int32Array`, ...) vectorize at `--opt` in every
  memory model (gc, rc, none, own). The shapes are `a[i] = f(a[i])`, `a[i] = b[i] op c[i]`, with
  bound `a.length`, an integer `n`, or a `number` `n` (**user decision 2026-12-08: `number`
  bounds are in scope**, see §4a).
- **G2.** The `micro.ts` loops (`Float32Array` and `number[]`, `a[i] = a[i] * 0.5 + 1`, n = 10000,
  20000 reps) approach the C number (~30 ms). Target: at most 40 ms in every model, against 86–89 ms
  now.
- **G3.** Alias tags also remove reloads outside vectorizable loops (object fields across element
  stores, e.g. particle updates, the ray tracer), without slowing any existing benchmark.

## Non-goals

- Vectorizing reductions (`s += a[i]`). **User ruling 2026-12-08: exact JS order.** Floating-point
  sums keep left-to-right order and bit-identical results with Node. A later opt-in (a flag or
  per-function marker) may come in a separate design.
- GPU kernels: no loop splitting in the device pipeline (`gpu.cpp`). Tags still reach kernels,
  because they come from the shared lowering (see Verification).
- Loop splitting in MLIRGen (front-end loop versioning). Considered and rejected; see Approaches.
- Per-element-type alias splitting (`Int32Array` elements vs `Float32Array` elements). One
  "element" class covers all element data. Finer trees can come later if a measured case needs them.
- Loops with calls that survive inlining, and changing the default target CPU.

## Anti-goals (failure even if benchmarks improve)

- **Any silent wrong answer.** A wrong tag lets LLVM reorder a store past a load of the same memory.
  Every access whose memory class is not certain gets **no tag** (no tag = may alias anything).
- Any change in what a program prints, in any memory model, AOT or JIT, host or GPU.
- Breaking the ownership passes' view of array writes under own: the grows-only `SetLengthOf` stays
  in MLIR as it is today.
- Breaking the GPU `.array_grow` trap / past-end fault handling.

## Approaches considered

- **A. Alias tags in lowering + LLVM loop passes (chosen by the user, 2026-12-08).** Lowering adds a
  small TBAA tree. IRCE splits typed-array window checks. A small LLVM pass of tslang's own splits
  loops on the array-length check whose out-of-range side grows the array. It works on IR after
  inlining (so `TypedArray.set` and small helpers are covered), touches neither MLIRGen nor the own
  passes, and helps non-loop code too. Risk: wrong tags give silent miscompiles. That needs a
  reinterpretation-site audit, an off switch, and the full test runs.
- **B. Front-end loop versioning in MLIRGen.** Recognise `for (let i = s; i < n; i++)`, check that
  the arrays are long enough, and emit a second loop with unchecked accesses. It still needs the tags
  for the reloads. It's syntactic, so it misses loops that only become simple after inlining. It must
  prove `b = a`-style sharing itself and duplicates bodies ahead of the own passes. Rejected.
- **C. Front-end hoisting of data pointers, no tags.** No miscompile risk from tags, but it fixes
  only recognised loops: field reloads stay, and nothing else benefits. Rejected.

## Design

### 1. Alias tags (TBAA) in LowerToLLVM

One TBAA root, `"tslang"`, with four scalar type nodes under it, each a direct child of the root:

| Class | Memory | Accesses that get it |
|---|---|---|
| `array header` | the `{data, length, capacity}` block of an array | `ArrayLayout` loads/stores of the header's data, length and capacity fields |
| `array element` | an array's data buffer | `ts.load`/`ts.store` whose reference comes from `ElementRefOp` (including `__loadInside`/`__storeInside`), element stores in grow/zero helpers |
| `object field` | heap storage of class instances | `ts.load`/`ts.store` whose reference comes from `PropertyRefOp` whose base is a class reference value (a `ClassType` instance pointer) |
| `shared value` | the payload slot of a `Shared<T>` box | `ts.load`/`ts.store` whose reference comes from `SharedValueRefOp` (e.g. `TypedArray.store.value`) |

*Designer's call (builder check):* `object field` is limited to class instances. Object literals
(`ObjectType`), tuples, and `this` bound to a `RefType<Tuple>` stay untagged, because a literal's
`this` may be the address of an array element or a local. `Shared` payloads get their own class,
not `object field`. Without a tag there, the `Float32Array` data pointer cannot be hoisted. A
separate class is never less sound than sharing one, provided every access to a `Shared` payload
goes through `SharedValueRefOp` (the §2 audit confirms this; any other path stays untagged).

Rules:

- **The class names the memory region, not the operation.** Every access to a region must carry the
  same class, or no tag. If an element is a value struct (tuple / struct element type), a field read
  inside an element (`PropertyRefOp` whose base is an `ElementRefOp` address) gets `array element`,
  never `object field`.
- **No tag when unsure.** Untagged: locals/allocas, globals, `Reference<T>` / `Opaque` / pointer
  casts (`PointerOffsetRefOp`, `Ref(...)`), `DataView`, strings and string-over-array data (#481), rc
  counts and any GC/runtime header words, vtables, bound refs, boxes, `any`. Also untagged: memcpy,
  memmove and memset intrinsics, which LLVM treats as touching their whole range anyway.
- The slot that *holds* an array's header pointer (a variable, a field, an element) is classified by
  where it lives: a local is untagged, a field slot is `object field`, an element slot is
  `array element`. It is never `array header`. (`ArrayLayout::headerForUpdate`'s read of the slot is
  therefore not a header access.)
- Float16: the u16 storage and the f16 view are both element data, so they share `array element` and
  stay ordered against each other.
- Tags are emitted only when optimizing (`--opt` / O2+). The compile option `--no-alias-tags` turns
  them off: an escape hatch for users, and the A/B switch for tests and bisecting.
- The same root and type-node names in every module (program, DefaultLib objects, JIT modules), so
  metadata merges consistently.

**Builder's call:** where the classification lives. The recommended place is a small helper used by
`LoadOpLowering`, `StoreOpLowering` and `ArrayLayout`. It looks through the original (unconverted)
reference operand's defining op: `ElementRefOp`, `PropertyRefOp`, or something else. Also the
builder's call: the exact set of `ArrayLayout` call sites, provided the rules above hold.

### 2. Reinterpretation-site audit (before tags are switched on by default)

List every place where the same memory is reached through two different access paths, and check
that one side of each pair is untagged. Sites known now:

- DefaultLib `Reference<...>` casts: 44 matches over `src/core/core.ts`, `src/generics/lib.generics.ts`
  (Atomics on elements, `valueRef`, `Ref(this._hidden)`) and `src/lib.{win32,linux,wasm}.ts`.
- Typed-array views sharing one `Shared<T[]>` store (`subarray`, views over one buffer), Float16
  u16/f16, `DataView`.
- Strings stored over array data (#481), static literal arrays (`@__ts_empty_array`, #479 static
  literal arrays), GPU view headers (`mlirGenTypedArrayView`), copy-on-write paths.
- Runtime C/C++ code (TypeScriptRuntime, gc) is compiled separately and carries no tslang tags.

The audit result goes in the PR description as a table: site, path A class, path B class, why safe.

### 3. IRCE for window checks

Add LLVM's `IRCEPass` (`InductiveRangeCheckElimination`) to the host pipeline. It must run after
LICM has made `count` invariant (tags needed) and before the loop vectorizer. The suggested extension
point is `registerScalarOptimizerLateEPCallback`, for O2/O3 only. **Builder's call:** the exact
extension point, verified in IR on `scaleF32`/`sumF32`. Branch weights on the window check (in-range
likely) can be added if IRCE's profitability check refuses without them.

### 4. Grow-check loop splitting (new LLVM pass, host pipeline)

A function pass, `ArrayGrowVersioningPass` (name is the builder's call), in `tslang/lib` next to the
other tslang LLVM passes. For each innermost loop in loop-simplify form:

- **Pattern.** A conditional branch on `iv < len` (signed; `len` possibly sign-extended from i32,
  as the IR today does `shl 32` / `ashr 32`). The branch must meet three conditions:
  - `iv` is an induction variable with step +1 and start ≥ 0.
  - `len` is loaded inside the loop from a location `L` (the header's length field).
  - The out-of-range successor leads to code that is allowed to write `L`. That is the
    `.array_grow.*` call under rc, gc and none, or the inline grows-only path under own.
- **Condition for the split.** Along the in-range path, nothing in the loop may write `L`
  (AliasAnalysis with the tags). The loop's trip bound `n` is loop-invariant.
- **Transform.**
  - Use `llvm::LoopVersioning` (or equivalent cloning).
  - In the preheader, compute `n <= len_at_entry`. `len_at_entry` is read through the same
    null-header → `@__ts_empty_array` select the loop uses.
  - In the fast copy, the branch becomes unconditional to the in-range side, so the grow side is
    dead.
  - The original loop is the slow copy, unchanged.
- **Why it is sound.** In the fast copy no iteration takes the grow side, so the only writers of
  `L` are gone. The length cannot shrink along the in-range path (checked above), so `iv < n ≤ len`
  holds for every iteration.
- **Several arrays per loop** (`a[i] = b[i] + c[i]` writes only `a`): one check per grown array.
  Reads already have no grow.
- **Placement.** After the loop passes that canonicalise the IV and run LICM, and before the
  vectorizer, so LICM can hoist the data pointer in the fast copy. Same extension-point question as
  IRCE; the builder settles it in IR.
- **Recognising the own form.** Under own the grow is inline (`ensureCapacity` → realloc call +
  header stores), not a call. The pattern rests on "the out-of-range successor's region is the only
  place `L` is written". It does not rest on the callee's name, so both forms match. The builder
  confirms on own IR from `vec.ts`.

### 4a. Integer trip counts for `number` bounds (LLVM pass, host pipeline)

Most TypeScript loops are `for (let i = 0; i < n; i++)` with `n: number`. `let i = 0` is s32, so
the test is `fcmp (sitofp i), n`. SCEV has no trip count for it, so neither §4 nor the vectorizer
applies. (Confirmed in the `micro.ts` IR: `sitofp i32` and `fcmp ogt double %n`.)

- **Pattern.** The loop's exit test compares `sitofp(iv)` with a loop-invariant double `n`
  (`olt`/`ole`/`ogt`/`oge`, either operand order, ordered or unordered). `iv` is an s32 or s64
  induction variable with step ±1.
- **Transform.** Version the loop.
  - In the preheader, check that `n` is within the IV type's range: `n <= INT_MAX` for an
    increasing IV, `n >= INT_MIN` for a decreasing one. NaN fails that check.
  - The fast copy compares integers against `m`: `ceil(n)` for `<`, `floor(n)` for `<=`, mirrored
    for `>` / `>=`. `m` is clamped to the IV range on the side that cannot overflow.
  - Every other input (NaN, ±Infinity past the range, `n` beyond the IV range) runs the original
    loop unchanged.
- **Why it is exact.**
  - For an integer `i` and a finite `n`, `i < n ⇔ i < ceil(n)` and `i <= n ⇔ i <= floor(n)`.
  - Inputs outside the checked range keep today's behaviour bit for bit. That includes NaN (zero
    iterations) and an s32 `i` wrapping when `n` > 2^31 − 1, as the s32 wrap ruling says.
- **Order.** Before §4 and IRCE, so they see an integer bound.
- **Builder's call.** Whether this is a separate pass or a step of the §4 pass, and the exact
  extension point.

### 5. Measurements and acceptance

- `vec.ts` kernels: `scaleNum`, `addNum`, `addLen`, `scaleF32`, `addF32arr` contain vector
  instructions (`<N x double>` / `<N x float>`) in rc, gc, none and own. `sumNum` and `sumF32` stay
  scalar (exact order).
- `micro.ts`: ≤ 40 ms for both loops in every model (median of 5; same machine as part (a)),
  measured for AOT at the default CPU and for JIT (host CPU). *Designer's call:* the merge gates are
  the IR checks (the loops vectorize) and no regression. The timings are reported in the PR. If AOT
  at baseline x86-64 misses 40 ms (2-wide SSE2 doubles), that is reported, not a blocker.
- Scope of targets (*designer's call*): tags, IRCE and the splitting pass are on for every target.
  The pattern match must not assume a 64-bit index; it handles the i32 index of wasm32, Android 32
  and other 32-bit targets, where there is no `shl 32` / `ashr 32`. Existing wasm/Android CI legs
  are the coverage there.
- Delivery (*designer's call*, per the batch-fixes-per-PR rule): one compiler PR, tags on by default
  at `--opt`, with the §2 audit table in its description.
- No regression beyond noise in `tslang/benchmarks/numeric` and `tslang/benchmarks/raytrace`. Each
  is measured with tags on and with `--no-alias-tags`.

## Tests

- **IR tests (ctest, the part (a) `.cmake` style):** a kernel file checked for vector types in the
  target functions under rc and own. Match on the `define` line, not just the function name
  (part (a) review note). Also checks that `--no-alias-tags` emits no `!tbaa`.
- **Miscompile guards (run tests, expected output, every memory model):**
  - A loop whose body pushes to, pops from or sets `length` of the written array.
  - The same through an alias (`const b = a`).
  - A loop calling a function that shrinks the array.
  - A loop writing `a[i]` with `i` past the end (the grow path is still taken).
  - Writes through a `Reference<>` into element data read back as elements in the same loop.
  - `DataView` over a typed array's buffer.
  - Two typed-array views over one store (`subarray`) written in one loop.
  - Float16 arrays.
  - Arrays of value structs with field writes.
  - Arrays of class instances with field writes (`ps[i].x += v`) next to element writes.
  - `number` bounds (§4a): fractional `n` (2.5 → 3 iterations), `n` = 0, negative `n`, NaN (0
    iterations), `-Infinity`, `i <= n` with fractional `n`, a decreasing loop
    (`for (let i = n - 1; i >= 0; i--)`), and `n` above 2^31 − 1. For the last one, test only that
    the fast copy is not taken; the original loop's wrap behaviour is unchanged.
- **IR test for §4a:** `micro.ts`-style kernels with `n: number` vectorize.
- Everything run with tags on and off must print the same output.

## Verification (before merge)

- Full `ctest -C Release -j 8` in the worktree, with the DefaultLib tests (DEFAULT_LIB_PATH set).
- DefaultLib release suite in gc, rc, none and own.
- GPU: GPU ctests and the GPU program set on the GPU worktree build (tags reach kernel lowering).
- JIT: the run tests cover it; also the `micro.ts` timing under `--emit=jit`.

## Left to the builder

- The classification helper's shape and location, and the exact `ArrayLayout` call sites (rules in
  §1 bind).
- Extension points for IRCE and the splitting pass (verified in IR).
- Pass name, file, and how it finds `L` and the IV (SCEV is fine).
- Whether branch weights are needed on the window and grow checks.
