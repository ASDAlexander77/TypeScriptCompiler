# `--own-report` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `tslang -mm=own --own-report` prints one remark for every place where `-mm=own` does something that costs at run time or changes a lifetime without a warning: a silent count, a string copy, a deferred release, a value made immortal. A copy of an `any` is reported only if it is made by `ts.StringCopy` too; Task 2, Step 1 finds out which op copies an `any` (`isCopyableValueAt` in `OwnershipInferencePass.cpp` says what may be copied) and adds it to the table if it is another.

**Architecture:** The report is a read of the function after the inference pass's last run, not a hook at each of the places that make these decisions. After `runOnFunction` finishes its real run, one walk finds the ops that carry a decision (`ts.Retain`/`ts.RetainSlot` marked `__own_counted`, `ts.StringCopy`, `ts.MakeImmortal`) and the releases the pass deferred (`usedDeferrals`), and emits `mlir::emitRemark` for each. This is the pattern `--stack-promotion-report` uses (`StackPromotionPass.cpp`, `limits.report`).

**Tech Stack:** C++ (MLIR pass), LLVM `cl::opt`, CMake/ctest with `PASS_REGULAR_EXPRESSION`.

**Spec:** [docs/own-rules.md](../../own-rules.md), "The decision order" (decisions 4 to 7) and "What runs at run time".

## Global Constraints

- The option changes no generated code: the IR of every corpus file is identical with and without it.
- A remark's text starts with `own-report: ` followed by one of exactly four words: `counted`, `copied`, `deferred`, `immortal`.
- Nothing is reported from the dry run or the trial run (`dryRun` is true there); only from the state the real run leaves.
- The inference pass runs on several functions at once. Tests match one line each with a regular expression and never depend on the order of remarks.
- No remark under any other memory model, and none when the option is absent.
- A place counted by `--own-fallback=count` already has a warning; it is reported as `counted` too, so the report is complete on its own.

## Review Focus

- A function the dry run accepts makes no repair: the report must print nothing for it, not a stale remark from a run that was thrown away.
- A function that fails (`functionFails`, or an error under plain own) must print no report: its counts are not built.
- An `await` continuation is a `func.func`, run by the second nest in `transform.cpp`: a copy made there must be reported.
- `ts.StringCopy` ops made by MLIRGen (not by inference) exist before the pass runs: they are copies too and are reported the same way; the test in Task 2 pins one.
- A value made immortal by `OwnershipSignaturePass` (`OwnershipSignatureKeepers.cpp`) is created before inference: the walk still sees its `ts.MakeImmortal`.

---

### Task 1: The option, plumbed to the pass

**Files:**
- Modify: `tslang/tslang/tslang.cpp` (beside `stackPromotionReport`, line 204)
- Modify: `tslang/tslang/transform.cpp` (the `extern` list near line 112; the two `createOwnershipInferencePass` calls, lines 206 and 208)
- Modify: `tslang/include/TypeScript/Passes.h` (`createOwnershipInferencePass`)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.h`, `tslang/lib/TypeScript/OwnershipInferencePass.cpp`
- Modify: `tslang/tslang/jitcache.cpp` (the option list near line 893, so a cached JIT module is not reused across the option)
- Test: `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Produces: `cl::opt<bool> ownReport("own-report", ...)`; `createOwnershipInferencePass(bool countsFallback = false, bool report = false)`; a member `bool report` on `OwnershipInferencePass`, copied by its copy constructor.

- [ ] **Step 1: Write the failing test.** In `CMakeLists.txt`, beside `test-stack-promotion-report-reaches-stderr`:

```cmake
add_test(NAME test-own-report-off-by-default
         COMMAND $<TARGET_FILE:tslang> --emit=mlir-affine --no-default-lib -mm=own
                 "${PROJECT_SOURCE_DIR}/test/tester/own/own_report_counted.ts")
set_tests_properties(test-own-report-off-by-default
                     PROPERTIES PASS_REGULAR_EXPRESSION "ts\\.Func"
                                FAIL_REGULAR_EXPRESSION "own-report:|Stack dump|Assertion failed")
add_test(NAME test-own-report-option-accepted
         COMMAND $<TARGET_FILE:tslang> --emit=mlir-affine --no-default-lib -mm=own --own-report
                 "${PROJECT_SOURCE_DIR}/test/tester/own/own_report_counted.ts")
set_tests_properties(test-own-report-option-accepted
                     PROPERTIES PASS_REGULAR_EXPRESSION "ts\\.Func"
                                FAIL_REGULAR_EXPRESSION "Unknown command line argument|Stack dump|Assertion failed")
```

`own_report_counted.ts` is the guide's example of a silent count:

```typescript
class Item { constructor(public v: number) {} }
class Taker { constructor(items: Item[]) { items.pop(); } }

function main() {
    const items = [new Item(7)];
    const first = items[0];
    new Taker(items);
    print(first.v);
}
```

- [ ] **Step 2: Run** `ctest -C Release -R test-own-report` in `__build/tslang/windows-msbuild-2026-release`. Expected: `test-own-report-option-accepted` fails with "Unknown command line argument".
- [ ] **Step 3: Add the option and pass it through.** `ownReport` in the same category as `stackPromotionReport`; the description: "-mm=own: report every place that is counted, copied, released later or made immortal without a warning".
- [ ] **Step 4: Run the two tests.** Expected: both pass.
- [ ] **Step 5: Commit.**

### Task 2: The report walk

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.h` (declare `void reportDecisions();`)
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (define it)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`runOnFunction`: call it after the real run on both exits that build the function - after `markCountedRetains()` under plain own, and after `warnCounted()` under the flag)
- Test: `tslang/test/tester/own/own_report_counted.ts`, `own_report_copied.ts`, `own_report_deferred.ts`, `own_report_immortal.ts`, `own_report_none.ts`; `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Consumes: `report` (Task 1); `usedDeferrals` (`llvm::SetVector<mlir::Operation *>`, already a member); `OWN_COUNTED_ATTR_NAME`.
- Produces: `void OwnershipInferencePass::reportDecisions()`.

What each remark is found by:

| Remark | Found by | Location |
| --- | --- | --- |
| `own-report: counted` | a `ts.Retain` or `ts.RetainSlot` with `OWN_COUNTED_ATTR_NAME` | the op's |
| `own-report: copied` | a `ts.StringCopy` | the op's |
| `own-report: deferred` | each op in `usedDeferrals` | the op's (the assignment whose old value is freed at the exit) |
| `own-report: immortal` | a `ts.MakeImmortal` or `ts.MarkImmortalCell` | the op's |

`usedDeferrals` must be read before `applyDeferredReleases` erases those ops' releases, or their locations kept aside there: the implementer checks which holds and keeps the locations in a member `deferredReported` if the ops are gone by the time the walk runs.

- [ ] **Step 1: Write the failing tests.** One test per file, each `--emit=mlir-affine --no-default-lib -mm=own --own-report`:

| Test | Source | `PASS_REGULAR_EXPRESSION` |
| --- | --- | --- |
| `test-own-report-counted` | `own_report_counted.ts` (Task 1) | `:6:[0-9]+: remark: own-report: counted` |
| `test-own-report-copied` | `class P { constructor(public name: string) {} } function main() { const p = new P("a" + 1); const q = new P(""); q.name = p.name; p.name = "b"; print(p.name, q.name); }` on separate lines, the assignment `q.name = p.name` on line 6 | `:6:[0-9]+: remark: own-report: copied` |
| `test-own-report-deferred` | the first `main` of `tslang/test/tester/tests/00tslang_issue_235_own_deferred.ts`, copied to `own_report_deferred.ts` | `remark: own-report: deferred` |
| `test-own-report-immortal` | the `@immortalizes` example of `docs/own-memory-model.md` (`handlers.push(h)`) | `remark: own-report: immortal` |
| `test-own-report-none` | `function main() { const a = [1, 2]; print(a.length); }` | `PASS` on `ts\\.Func`, `FAIL_REGULAR_EXPRESSION "own-report:"` |

Every test also has `FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed"`.

- [ ] **Step 2: Run** `ctest -C Release -R test-own-report`. Expected: the four positive tests fail (no remark printed), `test-own-report-none` passes.
- [ ] **Step 3: Implement `reportDecisions()`** as the table says, returning at once when `report` is false, and call it from `runOnFunction`.
- [ ] **Step 4: Run the tests.** Expected: all pass. If a line number differs, fix the test's source layout, not the regex's meaning.
- [ ] **Step 5: Add the three Review Focus tests:** `test-own-report-refused` (an `own_err_*.ts` file of the "use after move" family with `--own-report`: `FAIL_REGULAR_EXPRESSION "own-report:"`, `PASS_REGULAR_EXPRESSION "error:"`, `WILL_FAIL` not set - the regex decides); `test-own-report-await` (an `async` function whose continuation copies a string: `own-report: copied`); `test-own-report-fallback` (`own_report_counted.ts`'s shape that needs the flag - `h.node = n; g.node = n` - with `--own-fallback=count --own-report`: both `warning: -mm=own counts this object here` and `own-report: counted`).
- [ ] **Step 6: Run** `ctest -C Release -R "test-own-report"`, then the own tests: `ctest -C Release -R "own" -j 8`. Expected: all pass.
- [ ] **Step 7: Commit.**

### Task 3: No change to generated code, and the documentation

**Files:**
- Modify: `docs/own-memory-model.md` (after the `--verify-ownership` paragraph in "Code for one memory model")
- Modify: `docs/own-rules.md` ("What runs at run time": name the option)
- Modify: `docs/whats-new.md`

- [ ] **Step 1: Check the IR is unchanged.** For every file of `tslang/test/tester/tests` that compiles under own, compare `--emit=mlir-affine --no-default-lib -mm=own -o -` with and without `--own-report`, stdout only, run from a copy of the folder outside the repository (a compile there writes its output beside the source). Expected: no file differs.
- [ ] **Step 2: Write the guide paragraph**, with the output of `test-own-report-counted` pasted from a real run.
- [ ] **Step 3: Commit.**

---

## Verification of this plan (2026-12-10)

Checked against `e8210c74`: `stackPromotionReport` (`tslang.cpp:204`, `transform.cpp:112`), `createOwnershipInferencePass` (`transform.cpp:206`, `:208`), `markCountedRetains`, `warnCounted`, `usedDeferrals`, `applyDeferredReleases`, `OWN_COUNTED_ATTR_NAME`, `ts.StringCopy` created at eight places in `OwnershipInferencePass.cpp`, `MakeImmortalOp` in `OwnershipSignatureKeepers.cpp`, `test-stack-promotion-report-reaches-stderr`, `00tslang_issue_235_own_deferred.ts`. Measured on the same commit: of 1082 corpus files plain own compiles, 17 carry a counted retain, 199 a `ts.StringCopy` and 5 a `ts.MakeImmortal`. Not checked: that `own-report: copied` lands on line 6 in the copied example, and which `main` of the deferred test is the smallest.
