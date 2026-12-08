# Array Access Overhead Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the per-access overhead on `-mm=own` plain-array writes and on `TypedArray<T>` element reads/writes (GitHub #1144 items 5 and 6) without changing any program's behaviour.

**Architecture:** Part 1 adds a "not longer" fast path to the LLVM lowering of grows-only `SetLengthOf`; MLIRGen and the ownership passes are untouched. Part 2 adds two compiler built-ins, `__loadInside(array, index)` and `__storeInside(array, index, value)`, that access an element the caller has proved is inside the array: no grow check, no null-header select. The default library's `TypedArray.get`/`set` keep their window checks and call them.

**Tech Stack:** C++ (MLIR/LLVM 23; no new ops, attributes only), TypeScript default library, CMake/ctest.

**Spec:** `docs/superpowers/specs/2026-12-08-array-access-overhead-design.md`

## Global Constraints

- No behaviour change: out-of-window TypedArray reads give 0, writes are dropped; own writes past the end grow exactly as now; a negative index grows nothing.
- What MLIRGen emits for own `a[i] = v` stays byte-identical (the ownership passes read the unconditional grows-only `SetLengthOf` as a push: `OwnershipFacts.h` `growsOnly`).
- TypedArray layout (`store: Shared<T[]>`, `first`, `count`) unchanged: `typedArrayElementType` / `mlirGenTypedArrayView` (MLIRGenAccessCall.cpp ~4560-4683) read those names.
- No new call may appear on the built-ins' paths (they are compiled for GPU kernel callers' CPU twins too; `.array_grow` stays the only grow call).
- Work in a git worktree on a new branch from `origin/main` created with `--no-track`; never `git stash`, never `reset --hard`; stage whole files; commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Done = `ctest -C Release -j 8` all pass (WSL/Linux CI too), DL `tests.ps1` passes in every model (gc, rc, none, own; each in its own process), GPU tests pass on this machine.
- Two PRs: compiler (Tasks 1-3) then default library (Task 4), the DL PR built against the compiler PR's build.

## Review Focus

1. Own write on a `let a: number[] = []` (null header) at index 0 — must grow to length 1 and read back the value (Task 1 test `nullHeader`).
2. Own write at exactly `length` and far past it — grows, gap zero-filled (Task 1 tests `atEnd`, `farPast`).
3. Own negative-index write — length unchanged, nothing else written (Task 1 test `negative`).
4. A `subarray` window: write inside the window lands at `first + index` in the shared store and is seen through the parent; write past the window's end but inside the store is dropped (Task 4 test `subarray window`).
5. `Float16Array` / `Uint8ClampedArray` (ConvertingTypedArray over `TypedArray<u16>`/`<u8>`) still encode/decode through the new get/set (Task 4: existing `typed_array_float16.ts`, `typed_array_clamped.ts` must pass unchanged).

---

### Task 1: Own grows-only `SetLengthOf` fast path

**Files:**
- Modify: `tslang/lib/TypeScript/LowerToLLVM.cpp:1260-1340` (`SetLengthOfOpLowering`)
- Create: `tslang/test/tester/tests/00own_array_write_grows.ts`
- Modify: `tslang/test/tester/CMakeLists.txt` (register the test in compile + jit, models own, rc, none, gc — next to `00array_write_shared` at lines ~515 and ~1446)

**Interfaces:**
- Consumes: `ArrayLayout::headerForUpdate`, `ensureCapacity`, `zeroElements`, `lengthAddress`; `CodeLogicHelper::conditionalBlocksLowering(condition, thenBuilder, elseBuilder)` (CodeLogicHelper.h:159).
- Produces: nothing new for later tasks.

- [ ] **Step 1: Write the test `00own_array_write_grows.ts`** — a `main()` with `assert`s, run under every model:

```ts
function inside(a: number[]) { for (let i = 0; i < a.length; i++) a[i] = i * 2; }
function main() {
    const a: number[] = [0, 0, 0, 0];
    inside(a);
    assert(a.length == 4 && a[3] == 6, "inside: no growth, values written");
    a[4] = 8;                                   // atEnd
    assert(a.length == 5 && a[4] == 8, "atEnd grows by one");
    a[9] = 18;                                  // farPast
    assert(a.length == 10 && a[7] == 0 && a[9] == 18, "farPast grows, gap is 0");
    let e: number[] = [];                       // nullHeader
    e[0] = 1;
    assert(e.length == 1 && e[0] == 1, "nullHeader grows");
    const n: number[] = [1, 2];                 // negative
    n[-1] = 5;
    assert(n.length == 2 && n[0] == 1 && n[1] == 2, "negative grows nothing");
    const s: string[] = ["a"];                  // an element type that owns memory
    s[0] = "b" + n.length; s[2] = "c" + n.length;
    assert(s.length == 3 && s[0] == "b2" && s[2] == "c2", "owning elements");
    print("done.");
}
```

If `n[-1] = 5` does not compile or behaves differently on `main` today, record today's behaviour and assert that instead (the test pins current behaviour, it does not define new).

- [ ] **Step 2: Run it on the unchanged compiler under all four models (compile and `-jit`)** — Expected: PASS everywhere (it pins today's behaviour before the change).

Run: `ctest -C Release -R "00-own-array-write-grows" --output-on-failure` (from `__build\tslang\windows-msbuild-2026-release`, after re-running cmake so the new tests exist).

- [ ] **Step 3: Implement the fast path in `SetLengthOfOpLowering`**

For ops with `ARRAY_GROWS_ONLY_ATTR_NAME` only: keep `headerForUpdate` and the length load where they are (a null header is materialised exactly as today); replace the `select` of the longer length with `icmp sgt newLength, length` and put today's remaining code (`ensureCapacity`, release/zero of `[low, high)`, length store) in the then-branch of `conditionalBlocksLowering`, with an empty else-branch. Inside the then-branch `newLength` is the longer one, so the `grows`/`low`/`high` selects simplify to `low = length`, `changed = newLength - length`, `released = 0`. Ops without the attribute keep today's code unchanged.

- [ ] **Step 4: Rebuild and rerun Step 2's tests** — Expected: PASS in every model, compile and jit.

- [ ] **Step 5: Benchmark check** — build `micro.ts` (in the scratch folder named in the spec's notes, `typed-array-perf-findings.md`) with `--emit=exe --opt -mm=own` and `-mm=rc`. Expected: own `number[]` within ~15% of rc (was 190 vs 67 ms). Record both numbers for the PR description.

- [ ] **Step 6: Commit**

```bash
git add tslang/lib/TypeScript/LowerToLLVM.cpp tslang/test/tester/tests/00own_array_write_grows.ts tslang/test/tester/CMakeLists.txt
git commit -m "-mm=own: an element write inside the array skips the growth (GitHub #1144 item 6)"
```

---

### Task 2: `ElementRefOp` with a known non-null header

**Files:**
- Modify: `tslang/include/TypeScript/LowerToLLVM/ArrayLayout.h:237-248` (add `dataOfNonNull`)
- Modify: `tslang/include/TypeScript/LowerToLLVM/LLVMCodeHelper.h:885-906` (`GetAddressOfArrayElement` gains `bool headerNonNull = false`)
- Modify: `tslang/lib/TypeScript/LowerToLLVM.cpp:6400-6416` (`ElementRefOpLowering` passes the attribute through)
- Modify: `tslang/include/TypeScript/Defines.h:444` (add `#define ARRAY_HEADER_NONNULL_ATTR_NAME "__header_nonnull"` beside `ARRAY_GROWS_ONLY_ATTR_NAME`)

**Interfaces:**
- Produces: `ARRAY_HEADER_NONNULL_ATTR_NAME` — a unit attribute on `mlir_ts::ElementRefOp`; when present the lowering loads the data pointer straight from the header (no `icmp eq null` / `select @__ts_empty_array`). Task 3 sets it.
- Produces: `mlir::Value ArrayLayout::dataOfNonNull(mlir_ts::ArrayType, mlir::Value header)` — plain load of field `ARRAY_DATA_INDEX`.

- [ ] **Step 1: Implement `dataOfNonNull`, the `headerNonNull` parameter and the attribute check in `ElementRefOpLowering`.** No ElementRefOp carries the attribute yet, so output is unchanged.

- [ ] **Step 2: Rebuild; run `ctest -C Release -j 8 -R "array|typed"`** — Expected: PASS (no behaviour change). Tested end to end by Task 3.

- [ ] **Step 3: Commit**

```bash
git add tslang/include/TypeScript/LowerToLLVM/ArrayLayout.h tslang/include/TypeScript/LowerToLLVM/LLVMCodeHelper.h tslang/lib/TypeScript/LowerToLLVM.cpp tslang/include/TypeScript/Defines.h
git commit -m "ElementRef with a header known not to be null reads its data with no empty-array select"
```

---

### Task 3: `__loadInside` / `__storeInside` built-ins

**Files:**
- Modify: `tslang/include/TypeScript/MLIRLogic/MLIRCodeLogic.h:419-439` (both internal-name maps) and `callMethod` (~line 441): dispatch the two names
- Modify: same file, add `mlirGenLoadInside` / `mlirGenStoreInside` next to `mlirGenLoadReference`
- Modify: `tslang/include/TypeScript/VSCodeTemplate/Files.h:~63` (declarations beside `Deref`)
- Create: `tslang/test/tester/tests/00element_inside.ts`, `tslang/test/tester/tests/00element_inside_owning_error.ts`, `tslang/test/tester/element-inside-ir.cmake`
- Modify: `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Consumes: `ARRAY_HEADER_NONNULL_ATTR_NAME` (Task 2).
- Produces (for Task 4, TypeScript signatures as the library calls them):
  - `__loadInside<T>(array: T[], index: int): T`
  - `__storeInside<T>(array: T[], index: int, value: T): void`
  Contract: the caller guarantees `0 <= index < array.length` (so the header is non-null). Lowering: `ElementRefOp` (index cast to i32) carrying `ARRAY_HEADER_NONNULL_ATTR_NAME`, then `LoadOp` / `StoreOp` (value cast to the element type with `castFn`). Accepted element types: integer, float (f16/f32/f64/number) and boolean only; anything else is `emitError(location) << "__storeInside: the element type '" << type << "' owns memory; use an element assignment"` (same wording with `__loadInside`).

- [ ] **Step 1: Write `00element_inside.ts`** — `--no-default-lib`-safe, a mini window class like the library's:

```ts
class Win {
    data: f32[]; first: int; count: int;
    constructor(n: int, first: int) { const d: f32[] = []; d.length = n; this.data = d; this.first = first; this.count = n - first; }
    get(i: int): f32 { if (i < 0 || i >= this.count) return 0; return __loadInside(this.data, this.first + i); }
    set(i: int, v: f32) { if (i < 0 || i >= this.count) return; __storeInside(this.data, this.first + i, v); }
}
export function step(w: Win, n: int) { for (let i = 0; i < n; i++) w.set(i, w.get(i) * 0.5 + 1); }
function main() {
    const w = new Win(8, 2);
    step(w, 6);
    assert(w.get(0) == 1 && w.data[2] == 1 && w.data[1] == 0, "inside the window, at first + i");
    w.set(6, 9); assert(w.data.length == 8 && w.get(6) == 0, "past the window: dropped, read 0");
    const b: boolean[] = [false]; __storeInside(b, 0, true); assert(__loadInside(b, 0), "boolean");
    const i8: s8[] = [0]; __storeInside(i8, 0, -3); assert(__loadInside(i8, 0) == -3, "s8");
    const d2: f32[] = []; d2.length = 2;           // a Shared payload, as TypedArray's store is
    const shared = new Shared<f32[]>(d2);
    __storeInside(shared.value, 1, 4); assert(__loadInside(shared.value, 1) == 4 && __loadInside(shared.value, 0) == 0, "through a Shared payload");
    print("done.");
}
```

- [ ] **Step 2: Write `00element_inside_owning_error.ts`** — `const s: string[] = ["a"]; __storeInside(s, 0, "b");` registered with `PASS_REGULAR_EXPRESSION "the element type 'string' owns memory"` (as `test-compile-own-class-keyof-method-error` is registered, CMakeLists.txt:385-386), under rc and own.

- [ ] **Step 3: Write `element-inside-ir.cmake`** — modelled on `fresh-objects-folded.cmake`: for `mm` in none, rc, own, gc compile `00element_inside.ts` with `--emit=llvm --opt --opt_level=3 --no-default-lib`, cut out the body of `@step(` and fail if it matches `array_grow` or `__ts_empty_array`.

- [ ] **Step 4: Register the three tests (compile + jit for `00element_inside.ts`, models gc, rc, none, own) and run them** — Expected: FAIL ("no defined function found for '__loadInside'").

- [ ] **Step 5: Implement the two built-ins per the Interfaces block.** The array operand is read, never moved or counted: under `-mm=own` an internal function's argument must not take the array (check the own run of Step 1's `Shared` case; if own's call-argument rules move or refuse it, read the operand the way `mlirGenLoadReference` reads `Deref`'s).

- [ ] **Step 6: Rebuild; rerun Step 4's tests** — Expected: PASS.

- [ ] **Step 7: Full gate** — `ctest -C Release -j 8` (see memory note on ctest `-C Release` and DL lookup). Expected: all pass. Then GPU tests (`ctest -C Release -R gpu`). Expected: all pass.

- [ ] **Step 8: Commit, push, open the compiler PR**

```bash
git add tslang/include/TypeScript/MLIRLogic/MLIRCodeLogic.h tslang/include/TypeScript/VSCodeTemplate/Files.h tslang/test/tester/tests/00element_inside.ts tslang/test/tester/tests/00element_inside_owning_error.ts tslang/test/tester/element-inside-ir.cmake tslang/test/tester/CMakeLists.txt
git commit -m "__loadInside/__storeInside: an element the caller proved inside, with no growth or empty-array select (GitHub #1144 item 5)"
```

PR body: Task 1 and Task 3 benchmark numbers, "default-library PR follows".

---

### Task 4: Default library `TypedArray.get`/`set` use the built-ins

**Files (repo `I:\TypeScriptCompilerDefaultLib`, its own branch from its `origin/main`, `--no-track`):**
- Modify: `src/generics/lib.generics.ts:955-969` (`TypedArray<T>.get` / `set`)
- Create: `tests/typed_array_window.ts`

**Interfaces:**
- Consumes: `__loadInside<T>(array: T[], index: int): T`, `__storeInside<T>(array: T[], index: int, value: T): void` (Task 3).

- [ ] **Step 1: Write `tests/typed_array_window.ts`**

```ts
function main() {
    const all = new Float32Array(8);
    const sub = all.subarray(2, 6);
    for (let i = 0; i < sub.length; i++) sub[i] = i + 1;
    assert(all[2] == 1 && all[5] == 4 && all[1] == 0 && all[6] == 0, "subarray writes land at first + i");
    sub[4] = 99; sub[-1] = 99;
    assert(all[6] == 0 && all[1] == 0, "outside the window: dropped");
    assert(sub[4] == 0 && sub[-1] == 0, "outside the window: reads 0");
    const types = [new Int8Array(2).length, new Uint16Array(2).length, new Int32Array(2).length, new Float64Array(2).length];
    const i32 = new Int32Array(3); i32[1] = -7; assert(i32[1] == -7 && i32[0] == 0, "Int32Array");
    const f64 = new Float64Array(2); f64[1] = 0.25; assert(f64[1] == 0.25, "Float64Array");
    const u8 = new Uint8Array(1); u8[0] = 300; assert(u8[0] == 44, "Uint8Array wraps");
    assert(types.join() == "2,2,2,2", "lengths");
    print("done.");
}
```

- [ ] **Step 2: Run it against the current library under all four models** — Expected: PASS (pins today's behaviour).

- [ ] **Step 3: Change `get`/`set`:** keep each window check; replace `this.store.value[this.first + index]` with `__loadInside(this.store.value, this.first + index)` in `get` and with `__storeInside(this.store.value, this.first + index, value)` in `set`. Nothing else in the class changes.

- [ ] **Step 4: Build the library against the Task 3 compiler** (`build.bat release` with `TSLANG_LIB_PATH`, `GC_LIB_PATH`, `LLVM_LIB_PATH` cleared and `NoDefaultCurrentDirectoryInExePath` cleared — memory note `defaultlib-build-env-vars`); check the archives' LastWriteTime is from this run.

- [ ] **Step 5: Run `tests.ps1 -Model gc|rc|none|own`, each in a fresh `pwsh`** — Expected: no new failures against the pre-change baseline; `typed_array_window`, `typed_array_float16`, `typed_array_clamped`, `typed_array_methods`, `typed_array_length` pass in all four.

- [ ] **Step 6: Benchmark + IR check** — rebuild `micro.ts` and `cand.ts` from the notes folder with the new library, all four models. Expected: the `tD`/`tF32` loop's IR has no `array_grow` and no `__ts_empty_array`; Float32Array time ~15-25% lower than the spec's table (127/108/120/117 ms). Record numbers.

- [ ] **Step 7: Commit, push, open the DL PR** linking the compiler PR.

```bash
git add src/generics/lib.generics.ts tests/typed_array_window.ts
git commit -m "TypedArray get/set read and write the element through __loadInside/__storeInside (GitHub #1144 item 5)"
```
