# `--own-fallback=count` closures Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** With `-mm=own --own-fallback=count`, what an escaping closure captures (a copy, a value the function does not own, a cell) is counted as rc counts it, instead of refused.

**Architecture:** Inference offers the closure refusals to the count (arming the captured value's root, or the cell) instead of `reportingUncounted`; `countedGroup` treats a capture box fill like an object literal's field (`literalFieldStore`, #1315), and `keepCountedOps` keeps rc's retain at the fill as an extra owner. Cells become a counted unit of their own; `RetainCellOpLowering` lowers a counted `ts.RetainCell` under own to an extra owner of the cell.

**Tech Stack:** C++17, MLIR ts dialect, LLVM lowering; `.ts` tests registered in `tslang/test/tester/CMakeLists.txt`, ctest `-C Release`.

**Spec:** `docs/superpowers/specs/2026-12-13-own-fallback-closures-design.md`

## Global Constraints

- Plain `-mm=own` unchanged; rc unchanged. Every new acceptance gated on `countsFallback`.
- An object whose class may hold a function-typed field stays refused for counting (`mayHoldDescriptorField` unchanged).
- A cell is never counted while a group of its contents is counted too: such a function stays an error.
- Cycles rc leaks are accepted with the existing warning "a cycle through it is never freed"; looped tests use shapes without cycles.
- Decisions about a closure body are made from that body only, never by reading another function's body (#1301).
- Each accepted program prints rc's output; memory equal to rc at 10000 and 40000 rounds, and 1000000 for a throw shape (peak.py, 2 GB cap); churn of 64 objects before each read.
- Two PRs: PR 1 = Tasks 1-3 (branch `own-fallback-closures`), PR 2 = Tasks 4-6 (branch from main after PR 1 merges, or stacked on PR 1).
- Open each PR after targeted tests pass; add the full gate's results to the PR afterwards (USER 2026-12-13).
- Source files CRLF (python `newline=''`); commit explicit paths; never MLIRGenExpressions.cpp.

## Review Focus

- A captured const read again inside a loop after the closure escapes in the same round: counted per round, flat when looped — Task 1 test `loopRound`.
- A closure capturing a const that is then thrown, or a closure escaping inside `try`: counts given back on the unwind — Task 1 `thrown`, Task 4 `cellThrown`.
- A parameter captured by copy into a closure that is stored into a field of another object and the caller releases its argument afterwards: the closure keeps it — Task 2 `paramKept`.
- A captured `let` holding an object, reassigned after escape, the old object released exactly once — Task 4 `reassignedObject`.
- A number `let` captured by two closures and assigned by one: both see the new value and nothing leaks — Task 4 `sharedNumber`.

---

### Task 1: PR 1 — a captured const used after its closure escapes

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferenceClosures.cpp` (`checkEscapingCopies`, ~2678: under the flag arm the root and report through the counted path)
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (`reportUsedAfterEscapingCapture`: `reporting()` keeping `fn.armedSubject` when armed, instead of `reportingUncounted()`, under `countsFallback`)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`countedGroup`: a box fill is not a refusal; `keepCountedOps`: a counted retain right before the fill if own erased it; `decideEscaping`/the copy path must not erase the fill's retain of a counted value)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.h`
- Test: `tslang/test/tester/own/own_fallback_closure_copy_loop.ts`; CMakeLists.txt

**Interfaces:**
- Produces: `bool OwnershipInferencePass::captureBoxFill(mlir_ts::StoreOp store)` — true for a `ts.Store` into a `ts.PropertyRef` of a capture box (`closureOfBox`), the value not a `RefType` (a copy, not a cell). Used by Task 2 and Task 5.

- [ ] **Step 1: Write the failing test** `own_fallback_closure_copy_loop.ts` (class `S { seen = 0; v: number[] }`, `class Keeper { cb: () => number = () => 0 }`, `churn()` of 64 objects), functions returning numbers, summed over 10000 rounds, printed:
  - `usedAfter(i)`: `const s = new S(i); const k = new Keeper(); k.cb = () => s.seen + s.v[0]; s.seen = 2; churn(); return k.cb() + s.seen` (own_err_closure_escape_used's shape);
  - `twoClosures(i)`: `const t = new S(i); const a = new Keeper(); const b = new Keeper(); a.cb = () => t.seen; b.cb = () => t.v[0]; churn(); return a.cb() + b.cb()`;
  - `returned(i)`: `const s = new S(i); const f = () => s.v[0]; keepS.push(s); return f` called after churn (keepS cleared each 100 rounds);
  - `loopRound(i)`: inside `for (let r = 0; r < 3; r++) { const s = new S(r); handlers[r] = () => s.seen; total += s.seen }`;
  - `thrown(i)`: `usedAfter`'s shape in `try { if (i % 3 == 0) throw new S(7); ... } catch (e) { r = 1 }`.
  Expected: rc's total (record from `-mm=rc`).
- [ ] **Step 2: Verify it fails**: flag reports `'s' is captured by a closure that escapes, and is still used here`.
- [ ] **Step 3: Implement** the changes in Files; `captureBoxFill` beside `literalFieldStore`.
- [ ] **Step 4: Verify**: flag prints rc's total; plain own unchanged (same error).
- [ ] **Step 5: Memory**: rc vs flag at 10000/40000; `thrown` alone at 1000000.
- [ ] **Step 6: Register** (rc and flag); flagdiff over `own/` and the corpus programs of refusal 1; check each newly running own_err test's output against rc, loop it 40000 flat, add to `fallback_general_test`'s run list.
- [ ] **Step 7: Commit.**

### Task 2: PR 1 — a parameter (or `this`) captured by copy into an escaping closure

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (`reportShapeOfSecondReference`'s box-fill branch ~430-478: under the flag set `fn.armedSubject = fn.shapeSubject` and return false, so the count is offered, as the parameter path below it does)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (only if the parameter's group refuses the fill: use `captureBoxFill`)
- Test: extend `own_fallback_closure_copy_loop.ts`

**Interfaces:**
- Consumes: `captureBoxFill` (Task 1).

- [ ] **Step 1: Add to the test**: `paramReturned(c: S)` returning `() => c.v[0]` called after the caller's `c` is released and churn ran; `paramKept(c: S, k: Keeper)` storing `() => c.seen` into `k.cb`, the caller dropping `c` then calling `k.cb()` after churn. Update the expected total from rc.
- [ ] **Step 2: Verify it fails**: `a closure that escapes owns what it captures, but -mm=own cannot move 'c' into it: its value is the caller's`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify** rc's total; memory as Task 1 step 5.
- [ ] **Step 5: Register/check own_err tests** (own_err_closure_escape_param, own_err_closure_param_returned_borrow, 00shared_share, 00default_param_captures) as Task 1 step 6. **Commit.**

### Task 3: PR 1 — docs, PR, gate

- [ ] Docs: `docs/own-memory-model.md` (fallback: closures' copies counted; cells still errors until PR 2), `docs/superpowers/specs/2026-11-22-own-rc-fallback-design.md` dated entry, `docs/whats-new.md`.
- [ ] Push, open PR 1 ("Gate: running"); start the full gate (base build, full build, ctest, plain+flag jsweep, mm_fuzz ×3 at 300 seeds); on completion add results via `gh api -X PATCH .../pulls/N -F body=@file`.
- [ ] Final whole-branch review (fresh reviewer) before the gate result is posted; fix Critical/Important with a test first.

### Task 4: PR 2 — a cell counted

**Files:**
- Modify: `tslang/lib/TypeScript/LowerToLLVM.cpp` (`RetainCellOpLowering`: under own, an op with `OWN_COUNTED_ATTR_NAME` emits `emitExtraIncRef` on the cell pointer; others keep the error)
- Modify: `tslang/include/TypeScript/LowerToLLVM/OwnershipRoutineLogic.h` (only if no `emitExtraIncRef(cellPtr)` path exists for a cell)
- Modify: `tslang/lib/TypeScript/OwnershipInferenceClosures.cpp` (`decideEscaping`'s cell path: under the flag arm the cell as subject for "used after escaping capture" and `reportEscapingCellNotOwned`; when counted, keep every closure's `ts.RetainCell` of that cell and every `ts.ReleaseCell`)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`countable`/`countedUnitOf`: a cell `ts.Variable {captured = true}` is a unit; refused if a group of its contents is also counted; the counted retain marked `OWN_COUNTED_ATTR_NAME`; `countRefusedValues` must not skip it for `run.captureRetains`)
- Test: `tslang/test/tester/own/own_fallback_closure_cell_loop.ts`; CMakeLists.txt

**Interfaces:**
- Produces: `bool OwnershipInferencePass::countedCell(mlir_ts::VariableOp cell)` — true once a cell is counted in this function (Task 5 reads it in the same function only).

- [ ] **Step 1: Write the failing test** `own_fallback_closure_cell_loop.ts`: `reassignedNumber(i)` (`let n = i; handlers.push(() => n); n = n + 1; churn(); return handlers.pop()()`, 00tslang_issue_174 / own_err_closure_escape_twice shape); `sharedNumber(i)` (two closures over `let m`, one assigns it, both called); `reassignedObject(i)` (`let p = new S(i); const f = () => p.seen; p = new S(i + 1); churn(); return f()`); `sharedNever(i)` (`let shared = new S(k)` captured by two closures, never reassigned, 00owned_closures); `nested(i)` (`glb = glb + a` inside an inner closure); `cellThrown(i)` with a throw. Expected rc's total.
- [ ] **Step 2: Verify it fails** (`is captured by a closure that escapes, and is still used here`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify** rc's total; memory 10000/40000, `cellThrown` 1000000.
- [ ] **Step 5: Register/check** own_err cell tests as Task 1 step 6. **Commit.**

### Task 5: PR 2 — a closure returning or storing a captured object `let`

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (the "a value that borrows a captured variable cannot be stored, returned or captured" report ~596-605: under the flag arm the read's root - a read through a cell field of the closure's own box - for the count)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`countable`: such a read is a unit whose retain at the store or return is kept as counted - rc's retain - the cell keeping its own count)
- Test: extend `own_fallback_closure_cell_loop.ts`

- [ ] **Step 1: Add** `returnsCaptured(i)` (`let s = new S(i); const f = () => s; s.seen = 3; churn(); return f().seen + f().v[0]`) and `storesCaptured(i)` (closure pushing the captured `let` into an array it returns). Update expected from rc.
- [ ] **Step 2: Verify it fails** (`a value that borrows a captured variable cannot be stored, returned or captured`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify** rc's total and memory; **Commit.**

### Task 6: PR 2 — docs, PR, gate

- [ ] As Task 3, for cells (own-memory-model "What is still an error" list updated: closures removed except what stays).
