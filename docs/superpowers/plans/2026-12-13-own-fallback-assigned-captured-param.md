# `--own-fallback=count` assigned captured parameter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** With the flag, a parameter a closure captures and that is assigned keeps rc's count in its cell.
**Architecture:** In decideEscaping's parameter-cell walk (OwnershipInferenceClosures.cpp, `reportCapturedParamAssigned`),
under `countsFallback`: mark the cell counted. After the real run, insert a counted `ts.RetainSlot(cell)` right after the
cell is made; leave its `ts.ReleaseCell`s unmarked (an owning cell). Skip `assignsParameter`'s report for a counted cell.
**Spec:** `docs/superpowers/specs/2026-12-13-own-fallback-assigned-captured-param-design.md`

## Global Constraints
- Plain `-mm=own` unchanged; rc unchanged; every count given back exactly once.
- Flat against rc at 40000 and 400000 rounds (peak.py, churn of 64).

## Review Focus
- A closure that escapes (kept in a global array) and is called after the function returned: the cell outlives the frame.
- Assigned only on some paths: the cell's last release frees the caller's value only through the cell's own count.
- A string parameter (a string is copied by another repair: never counted twice).
- A throw after the assignment: the cell's release runs on the unwind.
- Two closures capturing the same assigned parameter.

### Task 1: Count the cell
- [ ] Failing test `own/own_fallback_assigned_captured_param_loop.ts` (the spec's shapes and the Review Focus), RED with "is a captured parameter and cannot be assigned".
- [ ] Implement; GREEN against rc's total; memory 40000/400000.
- [ ] Sweep tests/ + own/ (plain own no change; flag intended ERR->OK); the four programs against rc; `own_err_closure_param_assigned` to the run list. Commit.

### Task 2: Docs, PR, gate, review
- [ ] own-memory-model.md, rc-fallback spec entry, whats-new. PR; full gate; fresh opus review; fixes test-first; results in the PR.
