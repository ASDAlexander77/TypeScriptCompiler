# `--own-fallback=count` method values Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** With `-mm=own --own-fallback=count`, a refused method value of a class object or read through an interface is counted as rc counts it; and a function-typed interface property filled by a class method gets its object's tag under rc and the flag.

**Architecture:** Inference (OwnershipInference*.cpp) stops treating a method value as uncountable, offers a move into one to the counting step, and marks a counted method value `__own_counted_bound`; lowering (LowerToLLVM.cpp) gives a marked method value its object's tag (class descriptor, or the interface vtable's `INTERFACE_VTABLE_TYPE_SLOT`), so the existing counted-retain path (`retainClosureBoxExtraOwner`) gives the object an extra owner and the descriptor's release gives it back.

**Tech Stack:** C++17, MLIR (ts dialect), LLVM lowering; tests are `.ts` programs registered in `tslang/test/tester/CMakeLists.txt`, run by ctest (`-C Release`).

**Spec:** `docs/superpowers/specs/2026-12-13-own-fallback-method-values-design.md`

## Global Constraints

- Plain `-mm=own` behaviour unchanged; rc unchanged except section 3b (interface property filled by a class method gets the vtable tag).
- Every counted method value carries a non-null tag at run time, or stays refused (anti-goal 1).
- A method value is never both moved-in (`OWN_BOUND_OWNS_OBJECT_ATTR_NAME`) and counted (anti-goal 2): counting removes the move mark.
- A method value stored into a field of its own object stays untagged (`BOUND_TO_OWN_OBJECT_ATTR_NAME`; USER RULING 2026-11-30).
- New attribute: `OWN_COUNTED_BOUND_ATTR_NAME` = `"__own_counted_bound"` in `tslang/include/TypeScript/Defines.h` next to `OWN_BOUND_OWNS_OBJECT_ATTR_NAME`.
- Each accepted program prints rc's output; memory flat against rc at 10000 and 40000 rounds, and 1000000 for a shape with a throw (peak.py, 2 GB cap).
- Source files are CRLF: edit with python `newline=''`, never `sed -i`. New test files LF.
- Commit explicit paths only; never MLIRGenExpressions.cpp.

## Review Focus

- A method value of a counted object stored into a field of that same object (`this.fn = this.m` inside a counted group): stays weak, no leak — tested in Task 1 step 1 (`selfField`).
- An optional interface method missing on the object (`o.opt` read when the literal does not provide it): null `this`, must count and release nothing — tested in Task 2 step 1 (`missingOptional`).
- A method value that plain own already accepts (moved in, used once): output and memory unchanged from main — checked by the flag sweep and Task 1 step 6 (`movedOnce`).
- A counted method value in a function with a `try` and a throw: given back on the unwind — tested in Task 1 step 1 (`thrown`), looped 1000000 rounds.
- An interface over an object literal whose fields borrow (a borrowing record) read for a method value: borrowed fields not released — tested in Task 2 step 1 (`recordMethod`); if it fails, that shape stays refused with a stays-error test.

---

### Task 1: Class method values counted under the flag

**Files:**
- Modify: `tslang/include/TypeScript/Defines.h` (new attribute)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.h` (declare `isMethodValue`)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePlaceReads.cpp` (helper next to `reachedThroughDescriptor`)
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (`reportUseAfterMove`, ~line 1009)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`countedGroup` member check ~5072 and `refusedRetain` walk; mark counted method values after counting, in `keepCountedOps`)
- Modify: `tslang/lib/TypeScript/LowerToLLVM.cpp` (`getBoundObjectTypeTag` ~9820; carry the attr in `ThisSymbolRefOpLowering` / `ThisVirtualSymbolRefOpLowering` like `OWN_BOUND_OWNS_OBJECT_ATTR_NAME` at ~9109/9155)
- Test: `tslang/test/tester/own/own_fallback_method_value_loop.ts`; `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Produces: `bool OwnershipInferencePass::isMethodValue(mlir::Value value)` — true when `rootOf`-free walk of `value` through casts reaches a `ts.ThisSymbolRef` / `ts.ThisVirtualSymbolRef` of a class object (the `isView` case) or a `ts.InterfaceSymbolRef` of a method (bound_func result, not a field `ref`); Task 2 extends the interface half if needed.
- Produces: `OWN_COUNTED_BOUND_ATTR_NAME` on the method value's defining op; lowering reads it.

- [ ] **Step 1: Write the failing test** `own_fallback_method_value_loop.ts` (class `V { x; v: number[]; get() }`, `churn()` as in `own_fallback_record_try_loop.ts`), functions each returning a number, summed over 10000 rounds and printed:
  - `storedTwice(i)`: `const v = new V(i); h.f = v.get; h.g = v.get; churn(); return h.f() + h.g()` (h a local `H` with two `() => number` fields);
  - `usedAfter(keep, i)`: `const v = new V(i); const f = v.get; keep.push(v); churn(); return f() + keep[0].x`;
  - `callback(i)`: `const c = new V(i); return callWith(c.get, c) ` where `callWith(f, o) { churn(); return f() + o.x }`;
  - `inLet(i)`: `let m: () => number = new V(0).get; const v = new V(i); m = v.get; keep v in an array; churn(); return m()`;
  - `selfField(i)`: class `S { fn: () => number; constructor(public x) { this.fn = this.m } m() {..} }` held twice (`[s, s]`), `s.fn()`;
  - `thrown(i)`: the `usedAfter` shape inside `try { if (i % 3 == 0) throw new V(7); .. } catch (e) { .. }`.
  Expected output: rc's total (record it from `-mm=rc`).
- [ ] **Step 2: Run it to verify it fails**: `tslang --no-default-lib -mm=own --own-fallback=count --shared-libs=<RT> own_fallback_method_value_loop.ts`. Expected: `error: 'v' is used here after its value was moved` (and rc prints the total).
- [ ] **Step 3: Implement**:
  - `isMethodValue` as in Interfaces.
  - `reportUseAfterMove`: also offer `fn.usedAfterMoves.insert(fn.armedSubject)` when `countsFallback && dryRun` and `move` is a `ThisSymbolRef` / `ThisVirtualSymbolRef` view of a class.
  - `countedGroup`: the per-member descriptor refusal accepts a local whose every stored value and initializer `isMethodValue`; the `refusedRetain` walk accepts a retain whose operand `isMethodValue`.
  - After a group is counted (`keepCountedOps`): for each counted unit, each method value op reached from it (`ThisSymbolRef`/`ThisVirtualSymbolRef` users through views) without `BOUND_TO_OWN_OBJECT_ATTR_NAME`: remove `OWN_BOUND_OWNS_OBJECT_ATTR_NAME`, set `OWN_COUNTED_BOUND_ATTR_NAME`.
  - Lowering: carry `OWN_COUNTED_BOUND_ATTR_NAME` from the symbol-ref op to the `CreateBoundFunctionOp` as the owns-object attr is carried; in `getBoundObjectTypeTag`, `tagged = own ? (ownsObject || countedBound) : ...`, still null for `BOUND_TO_OWN_OBJECT_ATTR_NAME`.
- [ ] **Step 4: Run the test**: flag prints rc's total; plain own still errors.
- [ ] **Step 5: Memory**: peak.py rc vs flag at 10000, 40000 rounds; `thrown` alone at 1000000. Expected: flag within ~2 MB of rc at every length, no growth.
- [ ] **Step 6: Unchanged shapes**: `movedOnce` (`const v = new V(i); return v.get` looped 1000000) prints the same and peaks the same as main's build under plain own and the flag.
- [ ] **Step 7: Register and check own tests**: add the loop test (foreach over `"-mm=rc" "-mm=own --own-fallback=count"`, PASS = the total) after `test-jit-own-fallback-nested-tuple-reused-loop`; run `flagdiff.py` over `own/` against the base build; each own_err test that now runs (expected `own_err_method_value_twice`, `own_err_method_value_used_after`) is checked for rc's output and the warning, and added to the `fallback_general_test` run list.
- [ ] **Step 8: Commit** the files above.

### Task 2: Interface method values counted under the flag

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (`reportShapeOfSecondReference` interface branch ~402: arm `fn.armedSubject` under the flag instead of returning the dedicated error)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`countRefusedValues`/`countedGroup`: an interface method value is its own unit, countable when `isMethodValue`; mark `OWN_COUNTED_BOUND_ATTR_NAME` on its `InterfaceSymbolRefOp`)
- Modify: `tslang/lib/TypeScript/LowerToLLVM.cpp` (`InterfaceSymbolRefOpLowering` `!isRefCounted()` branch ~9285: with the attr under own, take the tag as the rc branch does: `VTableOffsetRefOp(.., INTERFACE_VTABLE_TYPE_SLOT)`, null when the optional method is missing)
- Test: extend `own_fallback_method_value_loop.ts`; CMakeLists.txt

**Interfaces:**
- Consumes: `isMethodValue`, `OWN_COUNTED_BOUND_ATTR_NAME` (Task 1).

- [ ] **Step 1: Write the failing test** — add to the loop test: `throughInterface(i)` (`let c = mkV(0).get; { const ig: IG = mkV(i); c = ig.get; } churn(); return c()`, the shape of `00bound_method_counts_object`); `interfaceReturned(i)` (`function via(o: IG) { return o.get }` with `IG` declaring `get(): number` as a method); `literalMethod(i)` (`const a: IFace = { val: i, print() { return this.val } }; const mt = a.print; churn(); return mt() + a.print()`); `missingOptional(i)` (an interface with `opt?(): number`, a literal without it, `const f = o.opt; return f === undefined ? 1 : 0`); `recordMethod(i)` (an interface over a literal holding a borrowed field and a method, the method value kept past a `churn()`). Update the expected total from rc.
- [ ] **Step 2: Run it to verify it fails** — flag: `a method read through an interface cannot be stored or returned` / `takes a second reference`.
- [ ] **Step 3: Implement** the three changes in Files.
- [ ] **Step 4: Run the test** — flag prints rc's total; plain own unchanged (`own_err_interface_method_value_returned` still errors under plain own).
- [ ] **Step 5: Memory** as Task 1 step 5. If `recordMethod` grows or crashes, refuse an interface whose vtable is a borrowing record's (`OWN_RECORD_BORROWED_FIELDS_ATTR_NAME` on the `NewInterface`) and move it to a stays-error test `own_fallback_record_method_value_stays_error.ts`.
- [ ] **Step 6: Register and check** — flagdiff over `own/` and the corpus files `00bound_method_counts_object.ts`, `00interface_object3.ts`; add own_err tests that now run to the run list.
- [ ] **Step 7: Commit.**

### Task 3: Interface property filled by a class method — tag under rc and the flag

**Files:**
- Modify: `tslang/lib/TypeScript/LowerToLLVM.cpp` (`CreateBoundFunctionOpLowering` / `getBoundObjectTypeTag`: where `this` comes from `ExtractInterfaceThis` and the function was read from a field slot tagged `INTERFACE_METHOD_CELL_TAG` — a method of the object — take the vtable's `INTERFACE_VTABLE_TYPE_SLOT` tag; under rc always, under own with `OWN_COUNTED_BOUND_ATTR_NAME`)
- Modify (if the field path needs the attr): `OwnershipInferencePass.cpp`, marking such a counted value as in Task 2.
- Test: `tslang/test/tester/tests/rc_interface_field_method_value_loop.ts`; CMakeLists.txt

- [ ] **Step 1: Write the failing test** — `interface HasFn { fn: () => number }`, `class C { v: number[]; constructor(public x) {..} fn() { return this.x } }`; looped 40000: `const f = viaInterface(makeC(i)); churn(); total += f()` where the C has no other owner after the call. Print the total. Expected: the total gc prints (`-mm=gc`).
- [ ] **Step 2: Verify it fails under rc** — wrong total, a crash, or (run under the quarantine heap recipe) a use after free; record which.
- [ ] **Step 3: Implement** the lowering change.
- [ ] **Step 4: Run under gc, rc and the flag** — all print gc's total; peak.py rc and flag flat at 10000 and 40000.
- [ ] **Step 5: Check rc is otherwise unchanged** — ctest `-R "bound_method|interface.*method|interface_function_typed"` all pass.
- [ ] **Step 6: Register** under `-mm=rc` and the flag; add `own_err_interface_method_value_returned` to the run list if it now runs under the flag. **Commit.**

### Task 4: Docs, gate, PR

**Files:**
- Modify: `docs/own-memory-model.md` (fallback guide: method values counted; what stays an error)
- Modify: `docs/superpowers/specs/2026-11-22-own-rc-fallback-design.md` (dated entry, as for #1334-#1338)
- Modify: `docs/memory-models.md` or the rc section that describes bound values, for section 3b's rc change (find the paragraph naming `getBoundObjectTypeTag` / interface method tags)

- [ ] **Step 1: Write the docs.**
- [ ] **Step 2: Full gate** (`gate<N>.sh`): base build of main, full build, `ctest -C Release -j 16` all pass, plain and flag jsweep show only intended files, `mm_fuzz.py --own-fallback` plain/`--classes`/`--deep` 300 seeds 0 failures. Announce to peer sessions first and send "gate done" after.
- [ ] **Step 3: Commit docs; push; open the PR** with the memory table and gate results.
