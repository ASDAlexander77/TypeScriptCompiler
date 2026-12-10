# String Append Builder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `s += x` on a local string appends in place (amortized O(len(x))), in every memory model and target, with no change to the string layout.

**Architecture:** A ts-dialect function pass after ownership inference rewrites each append site of a non-captured local `string` variable into a new `ts.StringAppend` op that carries two hidden `index` variables (length, capacity). The op's LLVM lowering copies into a builder-owned buffer the first time, appends in place while there is room, and grows with `MemoryRealloc`. Before every other use of the variable the pass stores capacity 0, so the builder never writes into a buffer anything else may hold.

**Tech Stack:** C++17, MLIR/LLVM 23 (ts dialect, TableGen ops), CMake/ctest, tslang test-runner.

**Spec:** `docs/superpowers/specs/2026-12-10-string-append-builder-design.md` (approved 2026-12-10). Read it first; this plan argues from it.

## Global Constraints

- No change to the heap block header, the string layout (`char*`, NUL-terminated) or the C boundary; objects and the default library from the current compiler link unchanged.
- Every memory model (gc, rc, none, own), JIT and exe, native and wasm (wasm32/wasm64, Emscripten) behave as today apart from speed.
- `null + "x"` stays `"nullx"` (`nullStringAsText`), whatever `s`'s first value.
- Generators are untouched (their locals are fields); fields, globals, captured variables are untouched.
- Growth: new capacity `max(16, 2 * (n + k + 1))` on the first copy, `max(2 * c, n + k + 1)` when full. Shrink at a reset point when spare > half the buffer and > 4096 bytes.
- Work in the worktree `I:\TypeScriptCompiler-strappend` on branch `string-append-builder`; build it in a build tree of its own (see the project memory "Worktree Release build setup": 3rdParty junctions), never in the main checkout's tree.
- ctest needs `-C Release`; run the full suite once at the end, not per task.

## Review Focus

1. An alias taken between appends (`const t = s; s += "x";`) must leave `t` unchanged - pinned in Task 2 (`aliasUnchanged`).
2. A call between appends that throws inside `try`, then an append in `catch`, must not write into a buffer the callee kept - pinned in Task 2 (`throwBetweenAppends`).
3. `s += s` (operand is the buffer itself, across a reallocation) gives the doubled text - pinned in Task 1 (`selfAppend`).
4. `s` reassigned (`s = "a"`) between appends, then appended, then the old value still read - pinned in Task 2 (`reassignBetween`).
5. A string built to megabytes in a loop and returned is not left at twice its size - pinned in Task 4 (`shrinkOnReturn` by IR check of the realloc at the reset).

---

### Task 1: `ts.StringAppend` op, its lowering, and the pass for plain append sites

**Files:**
- Modify: `tslang/include/TypeScript/TypeScriptOps.td` (next to `TypeScript_StringConcatOp`, ~line 2569)
- Modify: `tslang/lib/TypeScript/LowerToLLVM.cpp` (new `StringAppendOpLowering` after `StringConcatOpLowering` ~line 1535; add it to the pattern list ~line 11042)
- Modify: `tslang/lib/TypeScript/LowerToAffineLoops.cpp:3441` (add `mlir_ts::StringAppendOp` to the legal-op list beside `StringConcatOp`)
- Create: `tslang/lib/TypeScript/StringAppendBuilderPass.cpp`
- Modify: `tslang/lib/TypeScript/CMakeLists.txt` (add the file beside `RelocateConstantPass.cpp`)
- Modify: `tslang/include/TypeScript/Passes.h` (declaration)
- Modify: `tslang/tslang/transform.cpp` (pipeline, after the `MemoryModelOwn` inference block, before the `linkedByOthers && !noBorrowFactsExport` block, ~line 210)
- Modify: `tslang/tslang/tslang.cpp` (option)
- Create: `tslang/test/tester/tests/00string_append_builder.ts`
- Modify: `tslang/test/tester/CMakeLists.txt` (registration, end of file)

**Interfaces:**
- Produces:
  - `def TypeScript_StringAppendOp : TypeScript_Op<"StringAppend">` with `arguments = (ins TypeScript_Ref:$slot, TypeScript_Ref:$lengthSlot, TypeScript_Ref:$capacitySlot, Variadic<TypeScript_String>:$parts, UnitAttr:$releaseOld)`, no results.
  - `std::unique_ptr<mlir::Pass> createStringAppendBuilderPass();` in namespace `mlir::typescript` (Passes.h), a `TypeScriptFunctionPass` like `RelocateConstantPass`, run nested on `mlir::typescript::FuncOp` and on `mlir::func::FuncOp`.
  - Hidden variables: `ts.Variable` of `index`, initial 0, created right after the string variable's `ts.Variable`, attribute `__string_append_length` / `__string_append_capacity` (so later tasks and dumps can find them).
  - cl::opt `--no-string-append-builder` (bool, default false, category TypeScriptCompilerDebugCategory or the one `-no-stack-promotion` uses) that skips the pass.

- [ ] **Step 1: Write the failing runtime test** `00string_append_builder.ts`, each case a function asserting with `assert(cond, "name")` and `main` printing `done.`:
  - `loopAppend`: 1000 appends of `"["` give length 1000 and every char `[`.
  - `straightLine`: `let s = "a"; s += "b"; s += "c"; s += "d";` equals `"abcd"`.
  - `selfAppend`: `let s = "ab"; for (let i = 0; i < 12; i++) s += s;` gives length 8192, starts `"abab"`.
  - `nullStart`: `let s: string = null; s += "x";` equals `"nullx"`.
  - `numberPart`: `let s = ""; for (let i = 0; i < 3; i++) s += i;` equals `"012"`.
  - `returned`: a function building `"xyz"` by appends and returning it, result `"xyz"`.

- [ ] **Step 2: Register it** for `foreach(mm gc rc none own)`, `test-jit-00string_append_builder-${mm}` (`-jit -mm=${mm}`) and `test-compile-00string_append_builder-${mm}` (`-mm=${mm}`), the pattern at `test/tester/CMakeLists.txt:2857`. Add an IR test `test-compile-string-append-builder-ir`: `tslang --emit=mlir-affine -mm=rc --no-default-lib 00string_append_builder.ts -o -`, `PASS_REGULAR_EXPRESSION "ts.StringAppend"`; and `test-compile-string-append-builder-off-ir` with `--no-string-append-builder`, `FAIL_REGULAR_EXPRESSION "ts.StringAppend"`, `PASS_REGULAR_EXPRESSION "ts.StringConcat|ts.ArithmeticBinary"`.

- [ ] **Step 3: Run the tests; the IR test fails** (no op yet), the runtime tests pass (today's behaviour is correct, only slow).
  Run: `ctest -C Release -R "string.append.builder" --output-on-failure` in the worktree's build tree.

- [ ] **Step 4: Add the op** to TypeScriptOps.td with a description stating the three paths of the spec ("`ts.StringAppend` semantics") and `releaseOld` ("release the old value on the copy path, as the `ts.ReleaseSlot` the pass replaced would have").

- [ ] **Step 5: Implement `StringAppendOpLowering`** in LowerToLLVM.cpp. Values per the spec: `k` = sum of operand lengths (a `ts.Constant` operand's length as a constant, others `strlen` of `nullStringAsText(operand)`); paths c == 0 / fits / realloc as the spec's "`ts.StringAppend` semantics" section, with `ch.MemoryAlloc`, `ch.MemoryRealloc`, copies with `memmove` semantics where an operand may be the buffer. An operand equal to the old pointer is copied from the buffer's current (post-realloc) address. The copy path, when `releaseOld` is set and `compileOptions.tracksOwnership()`, releases the old value with `OwnershipRoutineLogic::emitReleaseSlot(stringType, slot)` *before* storing the new pointer (the slot still holds the old value). Under wasm, call through the same helpers `StringConcatOpLowering` uses (no raw `memory.copy`).

- [ ] **Step 6: Implement the pass** in StringAppendBuilderPass.cpp:
  - candidates: `ts.Variable` of `!ts.string`, `captured = false`, in this function;
  - an append site: `ts.Store(%r, slot)` where `%r` is `ts.ArithmeticBinary` with the `+` opCode (`SyntaxKind::PlusToken`, as `ArithmeticBinaryOpLowering` tests it) on string type, or `ts.StringConcat` without `allocInStack`, whose first operand is a `ts.Load(slot)` with that single use and `%r` has no use but the Store and an optional `ts.Retain(%r)`; the `ts.ReleaseSlot(slot)` immediately before the Store, if present, is erased and sets `releaseOld`;
  - a variable with at least one site gets the hidden variables and each site becomes `ts.StringAppend(slot, len, cap, rest-of-operands...)`, the Load/op/Retain/ReleaseSlot/Store erased;
  - **every other use of `slot`** (any op using it that is not one of the site ops just replaced) gets `ts.Store(0, cap)` inserted immediately **before** it. (Task 2 narrows this.)
  - A `+` whose left operand is a non-string (`1 + s`) is not a site.

- [ ] **Step 7: Wire it**: Passes.h declaration, CMake source, `transform.cpp` adds it for both nests when `!noStringAppendBuilder`, all memory models, JIT and exe.

- [ ] **Step 8: Build and run** `ctest -C Release -R "string.append.builder" --output-on-failure`. Expected: all pass, IR test finds `ts.StringAppend`, the `-off` test does not.

- [ ] **Step 9: Commit** `git add` the files above; message "String append builder: ts.StringAppend and its pass - s += x in place for a local string".

### Task 2: Escape resets proven by aliasing tests; safe reads that need no reset

**Files:**
- Modify: `tslang/lib/TypeScript/StringAppendBuilderPass.cpp`
- Modify: `tslang/test/tester/tests/00string_append_builder.ts`
- Create: `tslang/test/tester/tests/00string_append_builder_reads.ts` and its registration (IR test)

**Interfaces:**
- Consumes: Task 1's pass and op.
- Produces: `static bool isSafeRead(mlir::Operation *use)` in the pass: true for a `ts.Load(slot)` whose every result use is `ts.StringLength`, `ts.StringCompare`, `ts.LogicalBinary` on two strings, or `ts.Print`'s operand; such loads get no reset.

- [ ] **Step 1: Add the failing-if-wrong cases** to `00string_append_builder.ts`:
  - `aliasUnchanged`: `let s = "a"; s += "b"; const t = s; s += "c";` then `t == "ab"`, `s == "abc"`.
  - `passedToKeeper`: an array `keep: string[]`, loop of 5: `s += "x"; keep.push(s);` then `keep[0] == "x"`, `keep[4] == "xxxxx"`.
  - `capturedRead`: `s += "a"; const f = () => s.length;` - `s` is captured, so not a candidate: result as today.
  - `reassignBetween`: `let s = "a"; s += "b"; const old = s; s = "z"; s += "y";` then `old == "ab"`, `s == "zy"`.
  - `throwBetweenAppends`: `s += "a"; try { keepAndThrow(s); } catch { s += "b"; }` where `keepAndThrow` stores its argument in a module array then throws; afterwards the kept value is `"a"` and `s == "ab"`.
  - `compareBetween`: in a loop, `if (s == "xxx") hit = true; s += "x";` - `hit` true, final length right.
  - `asyncAppend`: an `async function` that appends `"a"`, `await`s a resolved value, appends `"b"` three times in a loop, returns `s`: `"abbb"` (the spec: async functions are builder sites).
  - `generatorAppend`: a generator that keeps `s += "g"` across three `yield s` - the yielded values are `"g"`, `"gg"`, `"ggg"` (generators are left as today; this pins that they stay correct).
- [ ] **Step 2: Run** under all four models; with Task 1's "reset before every other use" they must pass. Expected: PASS (these pin correctness before the narrowing).
- [ ] **Step 3: Write the IR test** `00string_append_builder_reads.ts`: a loop `s += "x"; total += s.length;`; `--emit=mlir-affine -mm=rc`: `PASS_REGULAR_EXPRESSION "ts.StringAppend"`, and a FileCheck-free regex that no `ts.Store` of a zero constant to the `__string_append_capacity` variable appears inside the loop body (match on the attribute name and the store; the implementer picks the regex against the actual dump). Run it: FAIL (Task 1 resets before every use).
- [ ] **Step 4: Implement `isSafeRead`** and skip resets for safe reads.
- [ ] **Step 5: Run** both tests, all models: PASS.
- [ ] **Step 6: Commit** "String append builder: reads that keep nothing need no reset; aliasing tests".

### Task 3: More append forms - `s = s + a + b`, template literals

**Files:**
- Modify: `tslang/lib/TypeScript/StringAppendBuilderPass.cpp`
- Modify: `tslang/test/tester/tests/00string_append_builder.ts`

**Interfaces:**
- Consumes: Task 1's site matcher.

- [ ] **Step 1: Add cases**: `multiPart`: `s = s + "a" + "b"` in a loop of 3 gives `"ababab"`; `templatePart`: ``s = `${s}<${i}>` `` for i in 0..2 gives `"<0><1><2>"`; `notFirst`: `s = "p" + s` in a loop of 3 gives `"ppp"` (not a site, still correct).
- [ ] **Step 2: Dump** `--emit=mlir-affine` for these and record in the pass's comment the shapes MLIRGen gives (a nested `ArithmeticBinary` chain, or `StringConcat` from `MLIRGenExpressions.cpp:1708` for templates).
- [ ] **Step 3: Extend the matcher**: a left-nested chain of string `+` whose leftmost leaf is the single-use `Load(slot)`, and a `StringConcat` whose first part is that Load, become one `ts.StringAppend` with the remaining parts in order. Add an IR test line: the `multiPart` function has one `ts.StringAppend` with two parts.
- [ ] **Step 4: Run** all models: PASS. **Step 5: Commit** "String append builder: chained + and template literals".

### Task 4: Shrink at reset points

**Files:**
- Modify: `tslang/lib/TypeScript/StringAppendBuilderPass.cpp`, `LowerToLLVM.cpp`, `TypeScriptOps.td`
- Test: IR test `test-compile-string-append-builder-shrink-ir`; runtime case in `00string_append_builder.ts`

**Interfaces:**
- Produces: `def TypeScript_StringAppendResetOp : TypeScript_Op<"StringAppendReset">` with `(ins TypeScript_Ref:$slot, TypeScript_Ref:$lengthSlot, TypeScript_Ref:$capacitySlot)`: if `cap - (len + 1) > cap / 2` and `cap - (len + 1) > 4096`, `MemoryRealloc(*slot, len + 1)` and store the pointer; then `cap = 0`. Task 1/2's inserted `Store(0, cap)` becomes this op.

- [ ] **Step 1: Runtime case** `shrinkOnReturn`: a function appends 100000 `"x"` and returns; result length 100000 and the text intact. **Step 2: IR test**: that function's lowered LLVM (`--emit=mlir-llvm`) calls `realloc` (or `ts_realloc`/`GC_realloc` by target/model; match `realloc`) on the return path. Run: FAIL.
- [ ] **Step 3: Implement** the op, its lowering, and switch the pass's resets to it. **Step 4: Run** all models: PASS. **Step 5: Commit** "String append builder: a built string is shrunk when it escapes".

### Task 5: Speed proof, wasm and Emscripten legs, docs

**Files:**
- Create: `tslang/test/tester/tests/00string_append_million.ts` + registration with `set_tests_properties(... PROPERTIES TIMEOUT 30)`
- Modify: `docs/` - the string section of the language/performance doc that describes `+` (find it with `grep -rn "concat" docs/*.md`), one paragraph: what is appended in place and what is not (fields, captured variables, generators)

- [ ] **Step 1: Test** `00string_append_million.ts`: 1,000,000 appends of `"["`, then `assert(s.length == 1000000)`, `print("done.")`; registered for `gc rc none own`, jit and compile, TIMEOUT 30 each. With `--no-string-append-builder` it would take minutes: check that once by hand (record the time in the commit message), do not register it.
- [ ] **Step 2: Run** it: PASS well inside 30 s.
- [ ] **Step 3: wasm and Emscripten**: build the wasm default library (scripts/build_wasm.bat in the DL repo, project memory "wasm32/wasm64 default lib + tests") and run `node tslang/test/wasm/run_tests.mjs --triple=wasm32,wasm64 "string_append"` and, with EMSDK set, `--triple=emscripten,emscripten-pthread "string_append"`. Expected: all PASS; json.ts's loop on wasm64 own far below 1.3 s (`node tslang/test/wasm/run_tests.mjs --triple=wasm64 --mm=own --suite=defaultlib "^json\.ts$"`).
- [ ] **Step 4: mm fuzzer**: add a string-append statement kind to `tslang/test/fuzz/mm_fuzz.py` (appends to a local, with aliases taken and passed between appends, the forms of Task 3) and run it for 200 programs per model with `--classes`: no divergence between models, no leak or crash reports (the spec's "Testing").
- [ ] **Step 5: Full ctest** `ctest -C Release -j 16` in the worktree build tree: 0 failures (environment as the main tree's; do not blank TSLANG_LIB_PATH). Plus `node run_tests.mjs --triple=wasm32,wasm64` whole corpus: 0 failures.
- [ ] **Step 6: Docs paragraph, commit** "String append builder: a million appends in time on every model and target; docs".
