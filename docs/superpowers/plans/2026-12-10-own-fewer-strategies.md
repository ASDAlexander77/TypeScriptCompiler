# Fewer ways to resolve a second reference under `-mm=own`: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Decided by the user, 2026-12-10:** options C and D. A count that plain own makes for a borrow prints a warning by default, and the deferred release is removed (what it covered is counted). Option B is not taken: nothing moves behind `--own-fallback=count`.

**Goal:** A reader of a program can say, from stated rules, what `-mm=own` does at each second reference: fewer mechanisms, and none that costs at run time without the compiler saying so.

**Architecture:** [docs/own-rules.md](../../own-rules.md) lists nine decisions. Decisions 5 (count silently) and 6 (defer the release) are repairs added to turn errors into working programs, and they overlap. Four options were put to the user (Task 1, kept below as the record); the answer is C with D. Task 2 makes the count say so with a warning, Task 3 removes the deferred release, and Task 4 writes the result into the rules page. The rulings of 2026-11-27 and 2026-11-28 stand: those borrows are still counted. The deferred-release design of 2026-12-05 is withdrawn.

**Tech Stack:** C++ (MLIR pass `OwnershipInferencePass`), ctest.

**Spec:** [docs/own-rules.md](../../own-rules.md), "The decision order" and "Open questions" 1 and 2. Rulings in force: a borrow used after a call that may free it takes a reference of its own (2026-11-27, TSLANG 219); a merged borrow and a `let` declared without a value are counted (2026-11-28); `--own-fallback=count` is a general rule (2026-12-09).

## Global Constraints

- Nothing that compiles today stops compiling (option C): a change that turns a running test into an error is a bug in the change, except in Task 3, Step 2, where it is reported to the user first.
- A program own accepts today and still accepts after the change frees every block exactly once: the gate of every task is the full ctest suite, the corpus sweep, and `mm_fuzz.py` in plain, `--classes` and `--deep` modes over 300 seeds each, with and without `--own-fallback`.
- A test that changes from "runs" to "error", or the other way, moves between the lists in `tslang/test/tester/CMakeLists.txt` in the same commit as the change that causes it, and is named in the commit message.
- `docs/own-memory-model.md` and `docs/own-rules.md` are updated in the task that changes the behaviour.

## Review Focus

- The default library's own build: if it relies on a silent count, it now prints warnings on every build of every program's library. Build it (`i:\TypeScriptCompilerDefaultLib`, `build.bat release own`) before and after, and list the warnings: each is either a place to rewrite in the library or one to accept.
- A program that compiled without a warning and now prints one: `--nowarn` hides it; a JIT run served from the JIT cache prints none.
- A function with a `try`: the deferred release is off there today, the silent count is not. Removing one changes which programs with a `try` compile.
- native_ts_graphics: it builds under own after its port. Count the warnings or errors the chosen option adds to it.

---

### Task 1: The choice (done: C and D)

Measured on 2026-12-10 at `e8210c74`, over the 1082 corpus files plain own compiles: 17 have a silently counted retain, 199 a string or `any` copy, 5 a value made immortal. The tests written for each mechanism: 97 files named `own_counted_*`, 15 named `own_deferred_*`.

| Option | What changes | What it breaks | Ruling reversed |
| --- | --- | --- | --- |
| **A. Keep all, make them visible** | Nothing in the model. `--own-report` (its own plan) lists every count, copy, deferral and immortal value. | Nothing. | None |
| **B. Counting only with the flag** | Decision 5 moves behind `--own-fallback=count`. Plain own is move, borrow, copy, defer, or error. The error's note says the flag would count it. | At least 17 corpus files and most `own_counted_*` tests need the flag. The default library must be checked. | 2026-11-27, 2026-11-28 |
| **C. Counting warns by default** | Decision 5 stays, and prints the warning the flag prints. `--nowarn` hides it. | Nothing stops compiling. Programs that were silent print warnings. | None in behaviour; the guide's "No warning is printed" changes |
| **D. One repair, not two** | Decision 6 (deferred release) is removed; what it covered is counted (decision 5). | The 15 `own_deferred_*` tests run counted, or - with B - need the flag. A count replaces a hidden local. | The deferred-release design of 2026-12-05 |

- [x] **Step 1: Ask the user**, with the table above. Answered 2026-12-10: C and D.
- [x] **Step 2: Record the answer** at the top of this file.

### Task 2: The silent count says so

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`runOnFunction`: the repairs `countLetsUsedAfterCalls`, `markMergeShares`, `countUninitializedLets`, and the `adapterCaptures` loop; `warnCounted`)
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp`
- Test: `tslang/test/tester/CMakeLists.txt`, `tslang/test/tester/own/own_counted_*.ts`

**Interfaces:**
- Produces: a member `llvm::SetVector<mlir::Value> silentlyCounted` on `OwnershipInferencePass`, filled by the three repairs with the unit (`countedUnitOf`) of each value they count; `warnCounted()` called under plain own too.

- [ ] **Step 1: Write the failing test.** `test-own-silent-count-warns`: the guide's `Taker` example (`own_report_counted.ts` in the report plan, or a copy) compiled with `-mm=own`, no flag. `PASS_REGULAR_EXPRESSION "warning: -mm=own counts this object here"`, `FAIL_REGULAR_EXPRESSION "error:|Stack dump|Assertion failed"`.
- [ ] **Step 2: Run it.** Expected: fails; the program compiles silently today.
- [ ] **Step 3: Warn.** The three repairs record what they count in `silentlyCounted`; after the real run under plain own, each gets the flag's warning at the borrow's use, with a note naming the call or the overwrite that would have ended the borrow. Text of the warning under plain own: `-mm=own counts this object here: it is used after it may be released or overwritten`.
- [ ] **Step 4: Move the tests.** Run `ctest -C Release -R "own" -j 8`; for each test that now fails only because of the new warning or error, add the expected warning to its expected output; a test that greps for the absence of warnings gets `--nowarn` only if the warning is not what it is about. List them in the commit message.
- [ ] **Step 5: Build the default library's own build and run its tests.** Expected: it builds, with warnings to review (see Review Focus).
- [ ] **Step 6: Update the guide** ("Owners, moves and borrows": the paragraph that ends "No warning is printed") and `docs/own-rules.md` (decision 5). Run the gate. Commit.

### Task 3: Remove the deferred release

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`deferrableRelease`, `applyDeferredReleases`, the members `deferredReleases` and `usedDeferrals`, their resets in `runOnFunction`)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePlaceReads.cpp` (the caller near line 2090)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.h`
- Test: `tslang/test/tester/own/own_deferred_*.ts`, `tslang/test/tester/tests/00tslang_issue_235_own_deferred.ts`

- [ ] **Step 1: Measure first.** With a temporary `return false;` at the top of `deferrableRelease`, run the 15 `own_deferred_*` tests and `00tslang_issue_235_own_deferred`. Record for each: counted and runs, or refused. A test that is refused shows a shape decision 5 does not cover; list them.
- [ ] **Step 2: Decide with the list.** If every test runs counted, go on. If some are refused, each is either a shape to add to `countLetsUsedAfterCalls` (a borrow whose owner's field is overwritten by this function, at most once) or a reason to keep the deferral: stop and tell the user which.
- [ ] **Step 3: Remove the code** and the temporary line. Update each test's expected output where a count's warning appears.
- [ ] **Step 4: Loop each of the 15 programs 3000 times and compare peak memory with rc's.** A count that is not given back shows here and nowhere else.
- [ ] **Step 5: Update the guide** ("Reading the errors": the bullet "A field given a fresh value in this function while a local still uses the old one") and `docs/own-rules.md` (decision 6 removed, open question 2 closed). Run the gate. Commit.

### Task 4: The rules page says what is true

**Files:**
- Modify: `docs/own-rules.md`

- [ ] **Step 1: Rewrite "The decision order"**: decision 5 becomes "Count, with a warning" under plain own, decision 6 goes, and open question 2 is closed. Mark `docs/superpowers/specs/2026-12-05-own-deferred-release-design.md` as withdrawn at its top, with the date and this plan's name.
- [ ] **Step 2: For decision 5, write the boundary as a rule.** Read `countLetsUsedAfterCalls`, `markMergeShares` and `countUninitializedLets` and state, in one paragraph each, the property of the borrow that makes it counted. Where the code is a list of shapes with no common property, say so and list the shapes: that list is the next thing to simplify.
- [ ] **Step 3: Commit.**

---

## Verification of this plan (2026-12-10)

Checked against `e8210c74`: `countLetsUsedAfterCalls`, `markMergeShares`, `countUninitializedLets`, `adapterCaptures`, `warnCounted`, `countedUnitOf`, `deferrableRelease` (`OwnershipInferencePass.cpp:1036`, called from `OwnershipInferencePlaceReads.cpp:2098`), `applyDeferredReleases`, `deferredReleases`, `usedDeferrals`; 97 `own_counted_*` and 15 `own_deferred_*` test files; the corpus figures. Not checked: whether the default library's own build contains a silent count, and how many warnings option C adds to native_ts_graphics.
