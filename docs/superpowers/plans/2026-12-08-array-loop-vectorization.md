# Array Loop Vectorization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Element-wise loops over `number[]`, numeric arrays and typed arrays vectorize at `--opt` in every memory model. Results stay bit-identical.

**Architecture:**
- LowerToLLVM attaches a four-class TBAA tree to loads and stores whose memory class is certain.
- Three LLVM-level additions run in the host pipeline: LLVM's IRCE (typed-array window checks), a tslang pass giving `number`-bounded loops an integer bound, and a tslang pass that splits loops on the array grow check.
- Nothing in MLIRGen or the ownership passes changes.

**Tech Stack:** C++17, MLIR LLVM dialect (`LLVM::TBAA*Attr`), LLVM new pass manager (`IRCEPass`, `LoopVersioning`, SCEV), CMake/ctest.

**Spec:** `docs/superpowers/specs/2026-12-08-array-loop-vectorization-design.md` (approved 2026-12-08).

## Global Constraints

- **No silent wrong answer.** An access whose memory class is not certain gets no tag.
- **Floating-point reductions keep exact JS order** (user ruling 2026-12-08). Tests check that
  `s += a[i]` loops stay scalar without `--fast-math`.
- **Four TBAA classes** under root `"tslang"`: `array header`, `array element`, `object field`
  (class instances only), `shared value` (`SharedValueRefOp`).
- **`--no-alias-tags`** turns tags off. Tags are emitted only with `--opt`. The option is part of
  the JIT cache key.
- **Everything is on for every target.** Pattern matching must not assume a 64-bit index.
- **Untouched:** the own grows-only `SetLengthOf` in MLIR, and the GPU `.array_grow` trap. No loop
  splitting in `gpu.cpp`'s device pipeline.
- **One compiler PR**, tags on by default, with the §2 audit table in the PR description.
- **Repo rules:**
  - Stage whole files.
  - Never `git stash` or `reset --hard`.
  - Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Run `gh auth switch --user ASDAlexander77` before any gh call.
  - Build: `ninja -j 4`.
  - Tests: `ctest -C Release -j 8`, with `DEFAULT_LIB_PATH` set so the DefaultLib tests run.

## Review Focus

1. **A value-struct element reached through `PropertyRefOp`** (tuple and struct elements, and an
   object literal's `this` pointing into an element) must not be tagged `object field`. Task 1
   guard: `00alias_guard_value_elements.ts`.
2. **A loop that shrinks the array on the in-range path**, through an alias or a call, must not be
   split. Task 4 guards.
3. **`number` bounds at the edges:** NaN, ±Infinity, `n` above 2^31 − 1, fractional `n` with
   `<=`, and decreasing loops. Task 5 guards.
4. **The own form of the grow check**, which is inline (realloc plus header stores) with no call.
   Task 4 IR test under `-mm=own`.
5. **32-bit index targets** (wasm32): the passes must not crash or misfire. Task 6 runs the
   existing wasm tests; Task 4 and Task 5 unit-check the i32-index shapes in their IR tests via
   `--emit=llvm -mtriple=wasm32-unknown-unknown`, when the build has the WebAssembly backend
   (skip otherwise).

---

### Task 1: Guard programs (before any tag exists)

Self-checking programs that must pass before and after every later task. They're written first, so
each later task runs against them.

**Files:**
- Create in `tslang/test/tester/tests/`:
  - `00alias_guard_reference.ts`
  - `00alias_guard_value_elements.ts`
  - `00alias_guard_class_fields.ts`
  - `00alias_guard_typed_views.ts` (needs the DefaultLib)
- Create: `tslang/test/tester/alias-guards-defaultlib.cmake`
- Modify: `tslang/test/tester/CMakeLists.txt`:
  - compile and jit registrations, × gc/rc/none/own, for the first three files;
  - one `add_test` for the DefaultLib script, with `DEFAULT_LIB_CANDIDATES` and
    `SKIP_REGULAR_EXPRESSION "SKIPPED:"`, modelled on `test-own-facts-246-virtual`.

**Interfaces:**
- Produces: the guard files. Tasks 4 and 5 add their own guards in the same style.

- [ ] **Step 1: Write the guards.** Each program computes in a loop and `assert`s exact values.
  Each one also runs a non-inlinable copy of the loop with the values printed, so a wrong reorder
  shows up as a failed assert.
  - `00alias_guard_reference.ts`:
    - In a loop, write through `Reference<f64>` (`ReferenceOf(a[i])`-style, as the DefaultLib
      Atomics do) into the element data of a `number[]`, then read the same element with `a[i]`.
    - Also write `a[i]` and read through the reference.
  - `00alias_guard_value_elements.ts`:
    - An array of tuples `[number, number][]`: field writes `t[i][0] = ...` next to whole-element
      copies.
    - An array of object literals with methods that set `this.x`, called as `arr[i].m()` in a loop
      that also reads `arr[i]`.
  - `00alias_guard_class_fields.ts`:
    - `ps[i].x += v` next to `a[i] = ps[i].x` on a `number[]`.
    - A class with a `number[]` field that is pushed inside the loop.
  - `00alias_guard_typed_views.ts`:
    - Two `subarray` views of one `Float32Array` written in one loop.
    - A `DataView` over a typed array's buffer, written and read alternately.
    - A `Float16Array` written and read.
- [ ] **Step 2: Run them all.**
  - Run: `ctest -C Release -R "alias-guard" -j 8`
  - Expected: PASS everywhere. The DefaultLib test prints SKIPPED only if no DefaultLib was found;
    make sure `DEFAULT_LIB_PATH` is set so it really runs.
  - These are guards, so there is no RED. Ledger that as a ruling.
- [ ] **Step 3: Commit:**
  `git add` the files above, then
  `git commit -m "Alias-tag guard programs (GitHub #1144 part b)"` with the trailer.

### Task 2: TBAA tags in lowering + `--no-alias-tags`

**Files:**
- Modify:
  - `tslang/include/TypeScript/DataStructs.h`: `bool aliasTags = false;` in `CompileOptions`.
  - `tslang/tslang/tslang.cpp`: `cl::opt<bool> noAliasTags("no-alias-tags", ...)`.
  - `tslang/tslang/opts.cpp`: `compileOptions.aliasTags = enableOpt && !noAliasTags`.
  - `tslang/tslang/jitcache.cpp`: add ` alias-tags=` to the key next to `fast-math=` (line ~889).
- Create: `tslang/include/TypeScript/LowerToLLVM/AliasTags.h`. Builder may rename it, but the
  interface below is fixed.
- Modify:
  - `tslang/lib/TypeScript/LowerToLLVM.cpp`: `LoadOpLowering` (~6011), `StoreOpLowering` (~6243).
  - `tslang/include/TypeScript/LowerToLLVM/ArrayLayout.h`: header data/length/capacity loads and
    stores, and `ensureCapacity`'s stores.
  - `tslang/include/TypeScript/LowerToLLVM/LLVMCodeHelper.h`: any element stores it emits
    directly.
- Create:
  - `tslang/test/tester/tests/00array_loop_vectorize.ts`: the kernel file, which grows in later
    tasks.
  - `tslang/test/tester/array-loop-vectorize-ir.cmake`.
- Modify: `tslang/test/tester/CMakeLists.txt`: register `test-array-loop-vectorize-ir`.

**Interfaces:**
- Produces:
  - `enum class AliasClass { None, ArrayHeader, ArrayElement, ObjectField, SharedValue };`
  - `AliasClass classifyReference(mlir::Value tsReference);` looks at the unconverted
    reference's defining op:
    - `ElementRefOp` → ArrayElement;
    - `PropertyRefOp` on a `ClassType` reference value → ObjectField;
    - `PropertyRefOp` whose base chain reaches an `ElementRefOp` → ArrayElement;
    - `SharedValueRefOp` → SharedValue;
    - anything else → None.
  - `void tagAccess(mlir::Operation *llvmLoadOrStore, AliasClass, const CompileOptions &);` does
    nothing for None or when `!aliasTags`.
  - `CompileOptions::aliasTags`.
- `array-loop-vectorize-ir.cmake` takes these variables, so later tasks only add names:
  - `-DVECTOR_FUNCS="f1;f2"`: these must contain `<N x double>` or `<N x float>`;
  - `-DSCALAR_FUNCS="g1"`: these must not;
  - `-DMODELS="gc;rc;none;own"`.
  - It matches the function's `define ... @name(` line, then the body up to `\n}`.
  - It also compiles once with `--no-alias-tags` and fails if the IR contains `!tbaa`.

- [ ] **Step 1: Write the IR test.**
  - Kernels in `00array_loop_vectorize.ts`:
    - `scaleInside(a: number[], n: int)`: `if (n <= a.length) for (...) __storeInside(a, i, __loadInside(a, i) * 0.5 + 1)`.
    - `sumInside(a: number[], n: int): number`: the same guard, `s += __loadInside(a, i)`.
    - A `main` calling both.
  - Register with `VECTOR_FUNCS=scaleInside`, `SCALAR_FUNCS=sumInside`.
- [ ] **Step 2: Run it.**
  - Run: `ctest -C Release -R test-array-loop-vectorize-ir`
  - Expected: FAIL, `scaleInside` has no vector type (the data pointer is reloaded every
    iteration).
- [ ] **Step 3: Implement.**
  - Add the option and the cache key.
  - Write `AliasTags.h`. It builds one `TBAARootAttr` named `"tslang"` and four
    `TBAATypeDescriptorAttr`s, each with the root as its only member at offset 0, using these exact
    names: `"array header"`, `"array element"`, `"object field"`, `"shared value"`. Access tags are
    `TBAATagAttr(type, type, 0)`.
  - Call `tagAccess` in `LoadOpLowering` and `StoreOpLowering` with `classifyReference(op.getReference())`.
  - Tag ArrayHeader in the `ArrayLayout` header accesses only. Per spec §1, the slot holding the
    header pointer is never ArrayHeader.
- [ ] **Step 4: Run it again.**
  - Run: `ctest -C Release -R "test-array-loop-vectorize-ir|alias-guard|element-inside"`
  - Expected: PASS.
- [ ] **Step 5: Run the full suite.**
  - Run: `ctest -C Release -j 8 > <workspace>/t2.log`
  - Expected: 0 failures.
- [ ] **Step 6: Commit:** `"Alias tags for array headers, elements, class fields and Shared values; --no-alias-tags"`.

### Task 3: IRCE for typed-array window checks

**Files:**
- Modify: `tslang/tslang/transform.cpp`: register `llvm::IRCEPass` for O2/O3 at an extension point
  after LICM and before the loop vectorizer. Start with `registerScalarOptimizerLateEPCallback`
  (~1280–1300, next to the existing callback).
- Modify: `00array_loop_vectorize.ts` and the test registration.

- [ ] **Step 1: Add the kernel.** Add `stepWin(w: Win, n: int)`, copying `Win` from
  `00element_inside.ts`: a class with a `f32[]` field, `first`, `count`, and `get`/`set` with the
  window check plus `__loadInside`/`__storeInside`. Add it to `VECTOR_FUNCS`. Add `sumWin` to
  `SCALAR_FUNCS`.
- [ ] **Step 2: Run.**
  - Run: `ctest -C Release -R test-array-loop-vectorize-ir`
  - Expected: FAIL on `stepWin`.
- [ ] **Step 3: Implement the IRCE registration.**
  - If IRCE's profitability check refuses, add `branch_weights` (in-range likely) to the window
    branch. That branch comes from the DefaultLib/user `if`; weights belong on the lowered
    `cond_br`, so an MLIR attribute on `ts.if` is not the place.
  - In that case, use `-irce-skip-profitability-checks` through `llvm::cl` options set
    programmatically, and ledger the ruling.
- [ ] **Step 4: Run.**
  - Run: `ctest -C Release -R test-array-loop-vectorize-ir`
  - Expected: PASS.
- [ ] **Step 5: Verify the real typed array by hand.**
  - With the DefaultLib env set, compile the scratch `vec.ts`:
    `--opt --emit=llvm -mm=rc`, then `-mm=own`.
  - Expected: `scaleF32` contains `<4 x float>`.
- [ ] **Step 6: Full ctest.** Expected 0 failures.
- [ ] **Step 7: Commit:** `"IRCE in the pipeline: window checks leave typed-array loops"`.

### Task 4: Grow-check loop splitting pass

**Files:**
- Create:
  - `tslang/include/TypeScript/Pass/ArrayGrowVersioningPass.h`;
  - `tslang/lib/TypeScriptArrayLoopPass/ArrayGrowVersioningPass.cpp`;
  - `tslang/lib/TypeScriptArrayLoopPass/CMakeLists.txt`, modelled on `TypeScriptAliasPass`. Add the
    components `Analysis Core Support TransformUtils ScalarOpts`.
- Modify:
  - `tslang/lib/CMakeLists.txt`: `add_subdirectory`.
  - `tslang/CMakeLists.txt` (~218) and `tslang/tslang/CMakeLists.txt` (~80): link the library.
  - `tslang/tslang/transform.cpp`: register it at the extension point chosen in Task 3, before
    IRCE. Task 5 later inserts its pass ahead of this one.
- Create, the guards:
  - `tslang/test/tester/tests/00alias_guard_grow_in_loop.ts`;
  - `tslang/test/tester/tests/00alias_guard_shrink_in_loop.ts`;
  - registrations × 4 models, compile and jit.

**Interfaces:**
- Produces: `class ArrayGrowVersioningPass : public llvm::PassInfoMixin<ArrayGrowVersioningPass> { llvm::PreservedAnalyses run(llvm::Function &, llvm::FunctionAnalysisManager &); };`
- Consumes:
  - the TBAA classes from Task 2 (AA must say the in-range path does not write the length field);
  - the extension point from Task 3.

- [ ] **Step 1: Write the guards.**
  - `00alias_guard_grow_in_loop.ts`:
    - `for (i < n) a[i] = ...` with `n > a.length` (the grow path is taken);
    - `n == a.length`;
    - `n == 0`;
    - a null array (`let a: number[]` never assigned, as the R1 null-header ruling allows).
  - `00alias_guard_shrink_in_loop.ts`, each in the loop body:
    - `a.pop()`;
    - `a.length = 0`;
    - `b.length = 0` where `const b = a`;
    - a non-inlined call that shrinks `a`;
    - a push to `a`.
    - Each asserts exact final contents and length.
- [ ] **Step 2: Add IR kernels.** Add `scaleNum`, `addNum` and `addLen` from the spec's `vec.ts` to
  `00array_loop_vectorize.ts` (plain `a[i] = ...` writes, `n: int` / `a.length` bounds). Add them to
  `VECTOR_FUNCS`; `MODELS` covers own.
- [ ] **Step 3: Run.**
  - Run: `ctest -C Release -R "test-array-loop-vectorize-ir|alias-guard"`
  - Expected: guards PASS; the IR test FAILs on `scaleNum`.
- [ ] **Step 4: Implement the pass** per spec §4.
  - For each innermost loop, find a branch `icmp slt iv, len`, with `len` possibly `sext`'d, or
    compared at the index width.
  - `iv` is an add-recurrence `{start,+,1}` with `start >= 0` (SCEV).
  - `len` is a load in the loop from pointer `L`.
  - Nothing reachable from the in-range successor, inside the loop, may write `L`. Check this with
    `AAResults::getModRefInfo` on every instruction in those blocks.
  - The loop's exit count is computable (`n` invariant).
  - Version with `llvm::LoopVersioning`:
    - the check in the preheader is `exitCount + start <= len_at_entry`, with `len_at_entry`
      loaded through the same null→`@__ts_empty_array` select;
    - in the fast copy, replace the branch condition with `true`.
  - One check per distinct `L`.
  - Do not match on callee names.
- [ ] **Step 5: Run.**
  - Run: `ctest -C Release -R "test-array-loop-vectorize-ir|alias-guard"`
  - Expected: PASS.
- [ ] **Step 6: Wasm check (Review Focus 5).** Compile `00array_loop_vectorize.ts` with
  `-mtriple=wasm32-unknown-unknown --emit=llvm --opt`, if supported by the build.
  - Expected: no crash, IR verifies.
- [ ] **Step 7: Full ctest.** Expected 0 failures.
- [ ] **Step 8: Commit:** `"Array loops split on the grow check: a checked-long-enough copy with no growth"`.

### Task 5: Integer bounds for `number`-bounded loops

**Files:**
- Create: `ArrayLoopIntBoundPass` (header and `.cpp`) in the same library as Task 4.
- Modify: `tslang/tslang/transform.cpp`: register it before Task 4's pass.
- Create: `tslang/test/tester/tests/00alias_guard_number_bound.ts`, with registrations × 4 models,
  compile and jit.

**Interfaces:**
- Produces: `class ArrayLoopIntBoundPass : public llvm::PassInfoMixin<ArrayLoopIntBoundPass>`.

- [ ] **Step 1: Write the guards.** Each counts iterations and writes `a[i]`, asserting exact
  counts and contents:
  - `n = 2.5` → 3 iterations;
  - `n = 0`;
  - `n = -3.5`;
  - `n = NaN` → 0;
  - `n = -Infinity` → 0;
  - `i <= 2.5` → 3 iterations (0, 1, 2);
  - `for (let i = n - 1; i >= 0; i--)` with `n = 4.5`;
  - `n = 2^31 + 5`: only that the program does what it did before. Read today's behaviour from a
    build without this pass and assert that. If today it never ends, keep the loop bounded by a
    `break` at a count and assert the count.
- [ ] **Step 2: Add the IR kernels.** Add `scaleNumBound(a: number[], n: number)` and
  `scaleWinBound(w: Win, n: number)` to `VECTOR_FUNCS`.
- [ ] **Step 3: Run.** Expected: guards PASS; the IR test FAILs on the new kernels.
- [ ] **Step 4: Implement** per spec §4a.
  - The exit test is `fcmp (sitofp iv), n` with `n` invariant, in any of
    `olt`/`ole`/`ogt`/`oge`/`ult`/`ule`/`ugt`/`uge` and either operand order. `iv` is an integer
    add-recurrence with step ±1.
  - Version the loop:
    - the guard is `n <= (double)INT_MAX` for an increasing IV (`>= INT_MIN` for a decreasing one),
      at the IV's width; NaN fails it;
    - the fast copy compares integers against `m = fptosi(ceil(max(n, INT_MIN)))` for `<`, or
      `floor` for `<=`, mirrored for `>`/`>=`.
  - Ordered and unordered predicates behave the same here, because NaN never reaches the fast copy.
- [ ] **Step 5: Run.** Expected: PASS.
- [ ] **Step 6: Full ctest.** Expected 0 failures.
- [ ] **Step 7: Commit:** `"number loop bounds compared as integers where exact, so array loops vectorize"`.

### Task 6: Measurement, audit, full verification, PR

**Files:**
- Modify: `tslang/benchmarks/numeric/README.md`, a short section with the before/after table.

- [ ] **Step 1: Write the audit table** (spec §2). For each site:
  - every DefaultLib `Reference<` use (`grep -rn "Reference<" src`);
  - subarray views;
  - Float16;
  - DataView;
  - strings over array data;
  - static literal arrays;
  - `mlirGenTypedArrayView`;
  - copy-on-write.

  Give path A class, path B class, and why it is safe (one side None, or the same class). Save it
  in the workspace for the PR.
- [ ] **Step 2: Measure `micro.ts`.**
  - The file is at the scratchpad `ta/micro.ts`. Copy it into the workspace.
  - Run it in gc, rc, none and own, AOT and `--emit=jit`, with tags on and with `--no-alias-tags`;
    median of 5.
  - Expected: both loops ≤ 40 ms. Not a gate; report the numbers.
- [ ] **Step 3: Benchmarks.** Run `tslang/benchmarks/numeric` and `raytrace` with tags on and off.
  - Expected: no regression beyond noise.
  - Any regression is investigated, then ruled on in the ledger.
- [ ] **Step 4: DefaultLib release suite** in gc, rc, none and own, against the worktree compiler
  (the part (a) `dltests.ps1` recipe).
  - Expected: same pass counts as baseline: gc 265, rc 260, none 261, own 248 of 266.
- [ ] **Step 5: GPU.** On the GPU worktree build (3rdParty LLVM with NVPTX/AMDGPU, see memory):
  - GPU ctests: expected 150/150;
  - the GPU program set: 55 programs, with `gpu_matmul_short` stopping with its RangeError by
    design.
- [ ] **Step 6: Full ctest** with `DEFAULT_LIB_PATH` set. Expected 0 failures.
- [ ] **Step 7: Commit the README, push, open the PR.**
  - Body: summary, the audit table, the timings, and the reductions ruling.
  - End with the Claude Code line.
