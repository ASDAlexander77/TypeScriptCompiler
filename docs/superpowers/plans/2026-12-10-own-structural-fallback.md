# `--own-fallback=count`, family by family: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Decided by the user, 2026-12-10:** per-value. The fallback stays what it is - the one value inference refuses is counted, with a warning at its place - and is extended group by group. The per-function "count mode" this plan first proposed is not built, and its prototype is not made. The file keeps its name; its subject is now the per-value work.

**Goal:** With `--own-fallback=count`, every refusal of ownership inference that a count can answer becomes a count and a warning, family by family, each family proved before the next is started.

**Architecture:** The mechanism is the one in force (`docs/superpowers/specs/2026-11-22-own-rc-fallback-design.md`): a refused value keeps all of rc's operations for it, marked `__own_counted`, and where own's IR has no operation to keep, a repair adds the count rc would have had (`countRefusedValues`, `holdRefusedBorrows`, `addLentResultCounts`, `retainKeptCountedArguments`). What changes is how the work is driven: from a table of what is still refused, grouped by the place that reports it, largest group first, with one way of adding a group and one gate. 231 of 363 `own_err` tests are still refused with the flag (2026-12-10); about 50 of those are declaration errors a count cannot answer.

**Tech Stack:** C++ (MLIR passes), Python (`tslang/test/fuzz/mm_fuzz.py`), ctest.

**Spec:** [docs/superpowers/specs/2026-11-22-own-rc-fallback-design.md](../specs/2026-11-22-own-rc-fallback-design.md) (the design in force: sections 3 and 7, constraints 3 and 5), and the user's ruling of 2026-12-09 that the flag is a general rule for every refusal ([docs/own-memory-model.md](../../own-memory-model.md), "Counted fallback").

## Global Constraints

- A program plain own accepts is decided the same with the flag: nothing in it is counted (the design's first anti-goal, and invariant I1 of `holdRefusedBorrows`).
- The fallback may make an object live longer than inference assumes, never shorter (the design's second anti-goal).
- Every counted place is a warning, at the place, whose note is the error it replaces.
- No change to plain own: its errors, its accepted programs and its IR before lowering stay as they are.
- Every task ends with the same gate: the full ctest suite; the corpus sweep (no file own accepts is lost or counted); `mm_fuzz.py --own-fallback` in plain, `--classes` and `--deep` modes over at least 300 seeds each, with no failure; the `own_err` audit count, which must not go down.
- A compile writes its output beside the source: run sweeps on a copy of the tests outside the repository.

## Review Focus

- A value counted in one function and released in another built without the flag, or in the default library: every own release honors a count, and each family's proof runs one program that crosses that line.
- A function with a `try`: several repairs are off there today. A family is not done until its tests with a `try` either run or are named in the guide as still errors.
- A repair that holds a value "until the function returns" in a loop: the hold is given back before the value is made again, or memory grows with the loop. The 30000-round run shows it.
- A value that is counted and also repaired by another route (a `let` the repair reshapes, a string that is copied): never both. The corpus sweep's "no accepted file is counted" catches the first; a string test in each family catches the second.
- A warning without a built program: a function that fails prints no "counts this object here" (`functionFails`).

---

## Stage 1: measure

### Task 1: The four internal errors

Four `own_err` tests stop with the lowering backstop's message when compiled with the flag (measured 2026-12-10 at `e8210c74`): `own_err_destructure_element_reassigned.ts`, `own_err_destructure_element_returned.ts`, `own_err_field_let_assigned.ts`, `own_err_pushed_let_popped.ts`. The message, `ownership inference left a retain behind` (`LowerToLLVM.cpp:699`, `:957`, `:1073`), is for the compiler's own mistakes: a retain reached lowering that inference neither erased nor marked `__own_counted`. Without the flag each gives its own error.

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` (where found)
- Test: `tslang/test/tester/CMakeLists.txt`

- [ ] **Step 1: Reproduce.** For each of the four: `tslang --emit=llvm --no-default-lib -mm=own --own-fallback=count -o - <file>`, with and without `--opt --opt_level=3`. Expected today, seen by hand for `own_err_field_let_assigned.ts` (reported at 10:9) and `own_err_pushed_let_popped.ts` (at 21:9): the warning `-mm=own counts this object here`, then `error: ownership inference left a retain behind` and `failed to legalize operation 'ts.RetainSlot'` (or `'ts.Retain'`). So a value was counted and warned about, and another retain in the same function was left neither erased nor marked.
- [ ] **Step 2: Write the failing test.** One ctest per file with the flag: `FAIL_REGULAR_EXPRESSION "left a retain behind|Stack dump|Assertion failed"`, and `PASS_REGULAR_EXPRESSION` either the file's own error (from `own_error_cases`) or `warning: -mm=own counts this object here`.
- [ ] **Step 3: Find the cause with `superpowers:systematic-debugging`.** The likely place is a value the trial run reported and no repair counted, whose retain the real run then left: `countedErrors` empty with `failureSignalled` set should have failed the function before lowering (`runOnFunction`, the block after `markCountedRetains()`).
- [ ] **Step 4: Fix so that each file either counts and runs like gc, or gives its own error.** A program that now compiles is run 3000 times in a loop and its peak memory compared with rc's, as the project's rule for a newly accepted program says.
- [ ] **Step 5: Run the gate. Commit.**

### Task 2: A table of what the flag still refuses, by report site

**Files:**
- Create: `tslang/test/fuzz/own_err_audit.py`
- Create: `docs/superpowers/specs/2026-12-10-own-fallback-refusals.md` (the table it prints)

**Interfaces:**
- Produces: `own_err_audit.py --tslang EXE --tests DIR --out FILE.md [--flag]`: copies `own_err_*.ts` to a temporary folder, compiles each with `--emit=llvm --no-default-lib --opt --opt_level=3 -mm=own` (and `--own-fallback=count` with `--flag`), and writes a table: message with names elided, count, and the files.

- [ ] **Step 1: Write the script and run it with `--flag`.** Expected on `e8210c74`: 132 of 363 compile; 231 refused under 95 messages; the largest groups are 13 "used here after its value was moved", 11 "a value that borrows 'X' cannot be stored", 11 "'X' borrows 'X' but is used here after it may be released", 11 "a value read out of the global", 9 "a parameter, returned here", 8 "a parameter, kept here", 8 "lent to 'X', but is given a new value before the call takes it".
- [ ] **Step 2: Add a column by hand: where the error is raised.** One of: inference (`OwnershipInference*.cpp`), signature pass (`OwnershipSignature*.cpp`), MLIRGen, a declaration check (the `@weak` and decorator errors, which are not ownership refusals and are out of scope). Use `grep` on the message text.
- [ ] **Step 3: Add a column: is there an rc operation to keep?** For one file of each inference group, compare `--emit=mlir-affine -mm=rc` with `-mm=own --own-skip-inference` at the reported line. This is constraint 5 of the design: where own's MLIRGen makes no local and no retain, nothing can be kept.
- [ ] **Step 4: Commit the script and the table.**

## Stage 2: one family at a time

The families of what the flag still refuses, by the first error of each of the 231 files (2026-12-10, `--no-default-lib`; Task 2's table replaces these figures):

| Files | Family | Raised by | A count can answer it |
| --- | --- | --- | --- |
| 41 | A borrow used after its owner let go | inference | Yes: hold the borrow (`holdRefusedBorrows`); the cases left are in a function with a `try`, a string or `any` that cannot be copied there, or reported about the owner |
| 29 | A borrow stored, returned or captured | inference | Yes where rc has a retain at the store; a borrow of a call's result needs the count after the call (`addLentResultCounts`) |
| 13 | Use after move | inference | Yes: the second taker's retain is kept |
| 11 | A global's value lent to a call that may replace the global | signature pass (`OwnershipSignatureGlobals.cpp`) | Yes: a count held across the call; the error is raised before inference runs, so the signature pass must defer it |
| 10 + 8 | A parameter returned or kept by an open function | signature pass | In a library only, after the closed-exports decision of the whole-program plan. There a count at the store or the return answers it, but the callers must not be told the fact |
| 10 | A closure that escapes while its captures are used | inference (`OwnershipInferenceClosures.cpp`) | Needs counted cells: `RetainCellOpLowering` is an error under own (the design's tier 2) |
| 8 | A lent argument given a new value before the call takes it | inference | Yes: hold the argument across the call |
| 7 | A global's initializer | signature pass | Partly done (ruling of 2026-11-30) |
| 6 + 6 | Moved in a loop; moved on some paths | inference | Yes: the value keeps rc's operations whole |
| 4 + 1 | Not classified; merged | inference | Yes, by the design's rule for a retain left over |
| 4 | Internal error | lowering | Task 1 |
| 28 + 17 + 4 | `@weak`/`WeakRef` rules, decorator rules, containers by design | declaration checks | No: these are not ownership refusals. They stay errors and are listed in the guide as such |
| 24 | Other | mixed | Task 2 sorts them |

### Task 3: The way a family is added, written once

**Files:**
- Modify: `docs/superpowers/specs/2026-11-22-own-rc-fallback-design.md` (a new section, "Adding a family")
- Modify: `tslang/test/fuzz/own_err_audit.py` (Task 2's script: `--family NAME` lists that family's files)

- [ ] **Step 1: Write the section**, from how batch 1 (#1176) and the fixes after it (#1178, #1179, #1181) were done. Its content, as rules:
  1. A family is added at its report site: the site arms the value it reports (`reporting()` and `armedSubject`), and the repair that answers it runs between the dry run and the real run.
  2. The repair acts only on what a second trial still refuses (invariant I1 of `holdRefusedBorrows`): a program plain own accepts is never counted.
  3. A counted value keeps every retain and release rc placed for it; a repair that adds a retain adds the release on every path out, the unwind paths too.
  4. A site that cannot leave its value's operations whole stays an error, and the guide says so.
  5. The proof of a family is: its `own_err` tests compile with the flag and print what gc prints; each newly accepted program is looped 3000 and 30000 times with its exit code and peak memory compared with rc's; `mm_fuzz.py --own-fallback` in plain, `--classes` and `--deep` modes over 300 seeds each finds nothing; the corpus sweep shows no file own accepts counted.
- [ ] **Step 2: Commit.**

### Task 4 and on: the families, largest first

One task per row of the table marked "Yes", in the table's order, each a pull request of its own, each following Task 3's section. For each:

- [ ] **Step 1:** `own_err_audit.py --flag --family <name>`: the files, and for three of them the rc and own IR at the reported line (is there an operation to keep, or must a repair add one).
- [ ] **Step 2:** For each test of the family, a ctest in the list `fallback_general_test` (`tslang/test/tester/CMakeLists.txt`, near line 7575): compiled with the flag, the warning expected, output equal to gc's. Run: they fail.
- [ ] **Step 3:** The repair, at the family's report site.
- [ ] **Step 4:** The proof of Task 3, rule 5.
- [ ] **Step 5:** The guide's "What it covers" and "What is still an error" (`docs/own-memory-model.md`, "Counted fallback") and the audit figure in `docs/own-readiness.md`. Commit.

Two rows are not "one repair":

- **Signature-pass errors** (a global lent to a call, a global's initializer, parameters of open functions): the pass reports before inference runs and outside `reporting()`. The first of these tasks adds the way for the signature pass to hand a refusal to inference as a value to count; the others use it.
- **Escaping closures:** needs a design of counted cells first (the fallback design's tier 2). Not planned here; it stays an error and the guide says so.

---

## Verification of this plan (2026-12-10)

Checked against `e8210c74`: the three `left a retain behind` sites in `LowerToLLVM.cpp`; `countRefusedValues`, `holdRefusedBorrows`, `addLentResultCounts`, `retainKeptCountedArguments`, `functionFails`, `failureSignalled`, `countedErrors`, `reporting`, `armedSubject` in the inference pass; the list `fallback_general_test` in `tslang/test/tester/CMakeLists.txt`; the family figures (first error of each refused file, grouped by the message's wording, measured with `--no-default-lib`). Not checked: which of the 24 "other" files a count can answer, and the claim that parameters of open functions matter only in a library once a program's exports are closed (it follows from the whole-program plan's Task 1, which is not built).
