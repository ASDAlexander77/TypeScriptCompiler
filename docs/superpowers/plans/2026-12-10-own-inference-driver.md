# One analysis, one rewrite, for `OwnershipInferencePass`: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `OwnershipInferencePass` decides a function by an analysis that changes nothing, followed by one step that applies the decisions, so that no run has to be undone and no state has to be cleared by hand between runs.

**Architecture:** Today `runOnFunction` runs `analyze` up to three times on the same IR: a dry run, a trial run (with `--own-fallback=count`), and the real run. Between them it clears about twenty members one by one, takes back the attributes the dry run set on ops (`dryRunAttrs`), and the repairs insert and erase ops. Each run must see what the next will see, and the recent crashes came from places where it did not. Stage 1 makes the existing structure safe to change without changing what it decides: a harness that proves the IR is identical, the per-run state in one object, and the dry run's attributes in a side table. Stage 2, which needs a design note first, turns the repairs into decisions too.

**Tech Stack:** C++ (MLIR pass), Python (the harness), ctest.

**Spec:** [docs/own-rules.md](../../own-rules.md), "The decision order" (the order of the runs and the repairs is the model's order, and must not change here).

## Global Constraints

- Stage 1 changes no decision. After every task the harness of Task 1 reports zero differences over the corpus, under `-mm=own` and under `-mm=own --own-fallback=count`, and every diagnostic is the same text at the same place.
- The pass runs on a module's functions on several threads: no new state outside the pass object, and nothing read from another function's body.
- One task, one commit; a task that cannot reach zero differences is reverted, not adjusted.
- After the last task of Stage 1: the full ctest suite, and `mm_fuzz.py` in plain, `--classes` and `--deep` modes, 300 seeds each, with and without `--own-fallback`.
- A compile writes its output beside the source: the harness works on a copy of the tests outside the repository.

## Review Focus

- A member that is cleared between runs on purpose and one that must survive them look the same in the header. `dryRunDiagnostics`, `countedValues`, `countedOrder` and `localLetCandidates` are filled by the dry run or the repairs and read by the real run: they belong to the function, not to a run.
- `quiet` and `refusingByDesign` are counters that nest inside a run; a state object reset in the middle of a `quietly` scope loses the count.
- An attribute the dry run set and the real run also sets: the side table must answer "set in this run" and the op's own attribute "set for good", and readers ask both.
- The copy constructor of the pass (`OwnershipInferencePass(const OwnershipInferencePass &)`) copies `countsFallback` only: the pass manager clones the pass per thread, and a state object must not be shared by the clones.
- Diagnostics emitted from the fallback's handler (`mlir::ScopedDiagnosticHandler` in `runOnFunction`) are matched to this thread; a refactor that moves emission out of the handler's scope changes which thread's handler sees them.

---

## Stage 1: no change in behaviour

### Task 1: The identity harness

**Files:**
- Create: `tslang/test/fuzz/own_ir_identity.py`

**Interfaces:**
- Produces: `own_ir_identity.py --tslang EXE --tests DIR --out DIR snapshot NAME` and `... compare NAME1 NAME2`. `snapshot` copies `DIR/*.ts` and `DIR/../own/*.ts` to a temporary folder and, for each file and each of `-mm=own` and `-mm=own --own-fallback=count`, stores the stdout of `--emit=mlir-affine --no-default-lib --opt --opt_level=3 -o -` and the stderr, with the temporary folder's path replaced by a fixed word. `compare` prints the files whose stdout or stderr differ and exits non-zero if any do.

- [ ] **Step 1: Write the script.** Normalise only the path. Do not normalise SSA value numbers: the same compiler on the same input gives the same numbers, and a change in them is a change in the order of work worth seeing.
- [ ] **Step 2: Check it is stable.** Take two snapshots with the same compiler and compare. Expected: zero differences. If some files differ between two runs of the same compiler, list them in the script as `UNSTABLE` with the reason found (the pass runs threaded; a diagnostic's order between functions may vary) and compare their stderr as sorted lines.
- [ ] **Step 3: Check it sees a change.** With a temporary edit that makes `deferrableRelease` return false, snapshot and compare with the first. Expected: a non-zero exit and the `own_deferred_*` files listed. Remove the edit.
- [ ] **Step 4: Commit the script. Keep the snapshot `base` for the tasks below.**

### Task 2: The state of a run in one object

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.h`
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (`resetFunctionState`, `runOnFunction`)
- Modify: the `OwnershipInference*.cpp` files, by the compiler's errors only

**Interfaces:**
- Produces: two structs nested in `OwnershipInferencePass`, and two members of those types:
  - `struct RunState` - everything `resetFunctionState()` clears today (it is called at the top of `analyze`): `drops`, `edgeReleases`, `slotClears`, `derivedCache`, `closures`, and the rest of that function's list. Member: `RunState run;`.
  - `struct FunctionState` - everything `runOnFunction` clears at its top: `localLetCandidates`, `countedValues`, `countedOrder`, `moduleHoldsDescriptorObjects`, `dryRunDiagnostics`, `dryRunCapture`, `countedErrors`, `unheldErrors`, `letsUsedAfterCalls`, `lentResultsCounted`, `deferredReleases`, `usedDeferrals`, `foldedReadsLeft`, `mergeShareRetains`, `uninitializedLets`, `adapterCaptures`, `reportSubject`, `armedSubject`, `failureSignalled`, `uncountedErrors`. Member: `FunctionState fn;`.
- `resetFunctionState()` becomes `run = RunState();` plus whatever it does that is not a clear; the top of `runOnFunction` becomes `fn = FunctionState();`.

- [ ] **Step 1: Move the members of `RunState`**, one commit-sized group at a time, fixing the uses the compiler reports (`drops` becomes `run.drops`). A member `resetFunctionState` does not clear stays where it is: do not decide here that it should be cleared.
- [ ] **Step 2: Build, snapshot, compare with `base`.** Expected: zero differences.
- [ ] **Step 3: Move the members of `FunctionState`** the same way. Some are cleared again in the middle of `runOnFunction` (`dryRunCapture`, `deferredReleases`, `usedDeferrals`, `foldedReadsLeft` after the trial run): keep those clears as they are, as `fn.dryRunCapture.clear()`.
- [ ] **Step 4: Build, snapshot, compare with `base`.** Expected: zero differences. Run `ctest -C Release -R "own" -j 8`.
- [ ] **Step 5: List what is left.** Every data member of the pass that is in neither struct, with one line each saying why (set once for the pass, a nesting counter, the run mode). Put the list in the header as a comment above the two structs. A member nobody can explain is a finding: name it in the commit message.
- [ ] **Step 6: Commit.**

### Task 3: The dry run writes no attribute onto an op

The dry run marks ops through `setAttrTracked` (21 calls in `OwnershipInferenceClosures.cpp`, `OwnershipInferenceKeptParams.cpp`, `OwnershipInferenceMoves.cpp`, `OwnershipInferencePass.cpp` and `OwnershipInferenceRecords.cpp`) and `runOnFunction` removes the marks afterwards from `dryRunAttrs`. Until they are removed, the IR is not the IR the function had.

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.h`, `OwnershipInferencePass.cpp` (`setAttrTracked`, the two loops over `dryRunAttrs`)
- Modify: every reader of an attribute that `setAttrTracked` sets

**Interfaces:**
- Produces: `bool OwnershipInferencePass::hasFact(mlir::Operation *op, llvm::StringRef name) const` - true when the op carries the attribute or `run.facts` holds the pair; `RunState::facts` of type `llvm::DenseSet<std::pair<mlir::Operation *, const void *>>` (the second is the `mlir::StringAttr`'s opaque pointer).
- `setAttrTracked` in a dry or trial run records into `run.facts` and sets nothing on the op; in the real run it sets the attribute as today.

- [ ] **Step 1: List the names.** `grep -n "setAttrTracked(" tslang/lib/TypeScript/OwnershipInference*.cpp`, and for each attribute name passed, every `hasAttr(` of that name in the `Ownership*` files, `LowerToLLVM.cpp` and `OwnershipRoutineLogic.h`. Only readers inside `OwnershipInferencePass` run during a dry run; the others see the real run's attributes and do not change.
- [ ] **Step 2: Change the readers inside the pass to `hasFact`.** A helper in `OwnershipFacts.h` that takes an op and reads the attribute cannot see the table: give it a parameter or move the question into the pass.
- [ ] **Step 3: Change `setAttrTracked`, delete `dryRunAttrs` and its two loops.** The comment in `runOnFunction` says the copies (`makeStringCopies`) are judged "with the dry run's facts still set" and the facts taken off after: `run.facts` must still hold the dry run's facts when `makeStringCopies` and the other repairs run, so the repairs run before the next `analyze` resets `run`.
- [ ] **Step 4: Build, snapshot, compare with `base`.** Expected: zero differences.
- [ ] **Step 5: Run the full gate of Stage 1** (the ctest suite and the three fuzz modes, with and without the flag). Commit.

## Stage 2: decisions as data (needs a design note first)

### Task 4: The design note

**Files:**
- Create: `docs/superpowers/specs/2026-12-10-own-inference-decisions-design.md`

- [ ] **Step 1: Write the note.** It answers, from the code as Stage 1 leaves it:
  1. What does `analyze` change in the IR besides what it puts in `toErase`? List every `builder.create`, `erase`, `setAttr`, `replaceAllUsesWith` and `moveBefore` reachable from it, with the function it is in. (`placeEdgeReleases`, `applyDeferredReleases`, `addLentResultCounts` and `releaseKeptParamsAtExits` are known ones.)
  2. What do the repairs change (`countLetsUsedAfterCalls`, `markMergeShares`, `countUninitializedLets`, `countRefusedValues`, `makeStringCopies`, `retainKeptCountedArguments`, `splitBorrowingLets`, `joinViewRetainPairs`, `holdRefusedBorrows`)? Which of them create ops the next `analyze` must see as if MLIRGen had made them?
  3. Can each repair be a decision instead - "this unit is counted", "this value is copied at this use", "this `let` is split" - that the analysis reads from a table and the rewrite applies once at the end?
  4. What is the smallest set of repairs that must stay as rewrites between runs, and why.
- [ ] **Step 2: Propose the target** as a struct, `Decisions`, with one member per kind of decision, and say which run fills it and what `apply(Decisions)` does. State what would still need a second run of the analysis.
- [ ] **Step 3: Ask the user to read the note** before Task 5 is planned in detail.

### Task 5: Build what the note decides (outline)

One repair per task, in the order the note gives, each proved by the harness of Task 1 at zero differences: the repair's rewrite moves to the end of `runOnFunction`, and the analysis reads its decision from the table. The trial run of `--own-fallback=count` goes when `holdRefusedBorrows` is a decision. The dry run goes last, when no repair is left between it and the real run.

---

## Verification of this plan (2026-12-10)

Checked against `e8210c74`: `runOnFunction` (`OwnershipInferencePass.cpp:386`), `analyze` (`:865`), `resetFunctionState` (`:1158`), `setAttrTracked` (`:1933`) and its 21 call sites, `dryRunAttrs`, `dryRun` (about 45 uses in the `OwnershipInference*.cpp` files) and `trialRun` (6), the members named in `FunctionState`, the repairs named in Task 4, `deferrableRelease`. Not checked: that the output of `--emit=mlir-affine` is stable between two runs of one compiler (Task 1, Step 2 finds out), and the full list of members `resetFunctionState` clears (it is longer than the five named here).
