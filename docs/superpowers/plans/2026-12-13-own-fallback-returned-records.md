# `--own-fallback=count` returned records Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** With `-mm=own --own-fallback=count`, a literal whose owning box holds values the function does not own (returned, or moved on) keeps rc's count for those fields, and the local temporary-tuple shapes are counted or named as a follow-up.

**Architecture:** In the function's own inference, where `reportShapeOfSecondReference`'s record branch (OwnershipInferenceDiagnostics.cpp:~679) refuses the whole-tuple `ts.Retain` of a literal built in a non-owning local, the flag instead counts it field by field. Each field whose stored value the function does not own (a parameter, or a read out of one) gets a counted `ts.Retain` before its store into the literal's tuple, and the whole-tuple retain is erased as own erases it. The signature pass is unchanged.

**Tech Stack:** C++17, MLIR ts dialect; `.ts` tests in `tslang/test/tester`, CMake registration, ctest `-C Release`.

**Spec:** `docs/superpowers/specs/2026-12-13-own-fallback-returned-records-design.md` (read its "Corrections" section first: it supersedes the design's fact-rewrite paragraph).

## Global Constraints

- Plain `-mm=own` unchanged; rc unchanged; every new acceptance gated on `countsFallback`.
- Never count a value own accepts (the signature pass is not changed).
- One counted retain per field whose value the function does not own; fresh fields move as own moves them (12-11 "As built": a whole-tuple retain leaked fresh fields).
- Each accepted shape prints rc's output; memory equal to rc at 10000 and 40000 rounds, 1000000 for a throw shape (peak.py, churn of 64).
- PR after targeted tests; gate results added later. CRLF sources edited with python `newline=''`; explicit `git add` paths.

## Review Focus

- A literal mixing a parameter field and a fresh field (`{ prev: p, items: [i] }`) returned: the fresh field released once, the parameter's count given back once.
- The same parameter stored in two fields of one literal: two counts, both given back.
- A literal returned on one path and a parameter returned on another: still an error or balanced.
- A literal built from a field of a parameter (`{ x: p.inner }`) and the parameter freed by the caller afterwards: the literal keeps it.
- A literal with a throw between the field stores and the return: no leak on the unwind.

---

### Task 1: The returned literal holding parameters, counted per field

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (the record branch: under the flag, not reported when the literal is counted)
- Modify: `tslang/lib/TypeScript/OwnershipInferencePass.cpp` / `OwnershipInferenceRecords.cpp` (where the literal's whole-tuple retain is refused: the per-field counted retains; a ledgered ruling decides the exact site)
- Test: `tslang/test/tester/own/own_fallback_returned_record_loop.ts`; CMakeLists.txt (rc and the flag)

- [ ] **Step 1: Write the failing test.** Functions returning numbers, summed over 10000 rounds, printed:
  - `viaValue`: `const f = <p>(a: p): W<p> => ({ a })` with `p = S`, read `f(s).a.v[0]` after churn, with the caller's `s` released;
  - `spread`: `function upd(t: Todo, f: Partial<Todo>) { return { ...f }; }` with string/object fields, read after churn;
  - `oneCaller`: path.ts's `addPath` called once with `undefined` (an owning box), its `key`/`typename` read;
  - the Review Focus shapes: mixed parameter + fresh field; one parameter in two fields; a field of a parameter; a throw between the stores and the return.

  Expected: rc's total.
- [ ] **Step 2: Verify it fails** under the flag with "an object literal that holds a value it owns is moved only into a local or returned as it is".
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify** rc's total; memory 10000/40000; throw shape 1000000.
- [ ] **Step 5: Sweep** own/ and tests/ against main (plain own: no changes; flag: intended ERR→OK only); check each newly running program against rc, and loop it 40000 times flat; add newly running own error tests to `fallback_general_test`'s list. **Commit.**

### Task 2: Local temporary tuples holding a fresh value

**Files:** as Task 1; Test: `tslang/test/tester/own/own_fallback_local_record_loop.ts`

- [ ] **Step 1: Failing test:** `rc_conditional_tuple_literal`'s shapes (`c ? (<[N, string]>[mk(i), "x"])[0] : null`, `.s`, `as N`, `d ?? ...`) and `declarationsAndAssignments`' nested destructuring default, read after churn. Expected rc's total.
- [ ] **Step 2: Verify it fails.**
- [ ] **Step 3: Implement** rc's counts for the temporary (the counted retain of the element read out, and the temporary's release where its scope ends). If this needs machinery beyond a bounded change, ledger a ruling, leave these shapes errors, and name them as a follow-up in the PR.
- [ ] **Step 4: Verify, loop, sweep, commit** as Task 1.

### Task 3: Docs, PR, gate, review

- [ ] Docs: `docs/own-memory-model.md` (fallback list), `docs/superpowers/specs/2026-11-22-own-rc-fallback-design.md` dated entry, `docs/whats-new.md`.
- [ ] Push, open the PR ("Gate: running"); full gate (full build, ctest, plain and flag jsweep, mm_fuzz ×3 at 300 seeds); fresh whole-branch review on opus; fix Critical/Important test-first; gate and review results added to the PR body.
