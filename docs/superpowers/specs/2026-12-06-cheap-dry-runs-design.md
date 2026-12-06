# Cheap dry runs: less work before the real compile

Date: 2026-12-06. Status: draft for approval.

## Intent

Make tslang compile faster by cutting the work MLIR generation does that is thrown away. Most of it is in the
**dry runs** (`dummyRun`): MLIRGen generates a function body into a temporary function only to learn its return
type and what it captures, then erases it. The user asked whether tslang could drop MLIR for speed. Measurements
say the passes and LLVM are a small part of compile time. MLIR generation is the large part, and much of that
is dry runs and repeated tree walks. So the target is the front end, not MLIR itself.

What matters most is JIT start and edit-compile turnaround on real programs (native_ts_graphics golden_line:
43,840 lines in 43 files). Separate compiles benefit the same way.

## Where the time is today (measured 2026-12-06, Release build, `--mlir-timing` and the sampler)

| module | total | MLIR generation | MLIR passes | LLVM translation + code |
|---|---|---|---|---|
| golden_line_world.ts (2,335 lines, no imports) | 0.40 s | 46% | ~30% | ~15% |
| golden_line_sound.ts (2,513 lines, imports world, train, soundbank) | 2.06 s | 77% | ~12% | ~6% |

The sampler (`tslang/benchmarks/compile-time/profile.ps1`) under-counts deep stacks, so its numbers are
proportions only. For golden_line_sound.ts, inside MLIR generation:

- **~30% tree walks of the AST** (`ts::VisitorASTBase::visit`, `static_pointer_cast`, `ptr_t` copies). The visible
  callers are `unnarrowWrittenInLoop` → `collectLoopWrites` (11.8% inclusive), which re-walks each loop's parts at
  every loop, and `collectElseSafeCases` (11.7%), which walks each condition. Both run again in every dry run and
  in the real run, and nested loops re-walk inner bodies once per enclosing loop.
- **~16% source locations** (`loc`, `loc2Fuse`, `locWithoutScope`, `FileLineColLoc::get`, `FileLineColRange`
  uniquing). A dry run's locations are discarded with its operations, except the ones it keeps (see constraints).
- **~20% creating MLIR objects:** `Operation::create`, `StorageUniquer` lookups, `StringAttr::get`, heap.
- **Every function body is dry-run at least once**, even when its return type is declared:
  `detectReturnType` in `mlirGenFunctionPrototype` (MLIRGenFunctions.cpp) is true for any function not yet
  discovered ("seems we need to discover it all the time due to captured vars"). Top-level functions and class
  methods of a top-level class capture nothing.
- `evaluate` (an expression generated into a throwaway block to learn its type) is another ~5-7%.

**Three generations of each body.** A top-level function is generated three times per compile of its module:
1. the return-type dry run (`discoverFunctionReturnTypeAndCapturedVars`), inside
2. the module discovery pass (`mlirDiscoverAllDependencies`, MLIRGenModule.cpp), which runs the whole module
   with `dummyRun = true` into a throwaway module and also generates the full body
   (`mlirGenFunctionLikeDeclaration` → `mlirGenFunctionBody`, no early exit for a dry run); then
3. the real pass (`mlirCodeGenModule`). There `getFunctionTypeMap()` already holds the function from discovery, so
   `detectReturnType` is false and there is no further dry run.
Other dry-run contexts: generic instantiation (MLIRGenGenerics.cpp) and type evaluation (`evaluate`,
MLIRGenTypes.cpp).

**Compile mode matters.** Compiled on its own (`--emit=obj <file>`, as `profile.ps1` does), a module runs the
discovery pass and full code generation of every imported source file inside its own MLIR generation, so most
of golden_line_sound.ts's 2.06 s is likely world, train and soundbank. Under the JIT cache (#1138-#1141), a
recompiled file reads cached imports from their declarations, so the time is spread differently.

## Goals

- Golden_line under the JIT measurably faster: cold start (cache emptied) and the edit-one-file case (edit
  `golden_line.ts` with every module cached). Target (my call, 2026-12-06): MLIR generation of those runs down by
  a third. These JIT runs are the numbers that judge each step and decide phase 2; the single-file
  `--emit=obj` profile of golden_line_sound.ts is a secondary check, reported alongside. Measuring MLIR
  generation per file under the JIT cache (per-stage timing on the cache's compile, or a trace) is the builder's
  to set up as step 0.
- No change to any program's meaning: object files byte-identical to today's for the test suite and golden_line,
  except where a change is designed to differ and says why.
- Each step lands on its own, measured, with the suite green.

## Non-goals

- Removing MLIR, or replacing MLIR passes or the LLVM path.
- Changing the language, error messages, or what any memory model accepts.
- Generated code speed.

## Anti-goals

- A second type checker that can disagree with the real run. Any type-only path (phase 2) must be checked
  against the real run on the whole suite, and must fall back to a dry run whenever it is not sure.
- Speed bought with nondeterminism (objects must not depend on thread timing or hash order).

## Constraints

- Dry runs do more than find a return type. A run also fills `PassResult` (bare returns, unresolved returns,
  captured outer variables with the location of their first use for capture errors, extra fields in a context
  `this`), sets `funcProto->setDiscovered`, records `functionsWithUnresolvedReturn`, and, as a side effect,
  discovers nested functions, classes and generic instances. Skipping a run must keep every one of these, or
  prove it has nothing to give.
- Locations survive dry runs in some places: `outerVariableUses` keeps `mlir::LocationAttr`s for diagnostics,
  and postponed messages carry locations. A cheaper location in a dry run must not reach a diagnostic or the
  real run's IR.
- The JIT cache compiles files on several threads with one `MLIRContext` per file
  (PR #1138): any new cache must be per `MLIRGenImpl`, never process-wide.
- Linux CI builds MLIRGen with `-fno-exceptions`.
- `--di` (debug info) uses locations heavily: phase 1 changes must keep `--di` output identical.

## Approaches considered

1. **A type-only pass for dry runs (no MLIR).** Most saving in theory. It re-implements tslang's typing
   (narrowing, unions, generics, own/rc rules) beside MLIRGen, and has to agree with it exactly. Months; any
   difference is wrong code, not an error.
2. **Make dry runs cheap on the one code path.** Skip runs that can learn nothing, cache the tree walks, skip
   location building in dry runs. Weeks, step by step, checked by comparing objects.
3. **2, then 1 only for what the profile still shows hot. Chosen by the user (2026-12-06).** Phase 1 is
   approach 2. Phase 2 is a narrow type-only path for the hottest shapes left, with fallback to a dry run.

## Design

### Phase 1: cheap dry runs (one PR per step, measured before and after)

**1a. Skip the dry run where it can learn nothing.** A function whose return type is declared, that is not a
generator, not async, not an arrow or function expression, not nested in a function, and whose class (for a
method) is declared at the top level, captures nothing, and its return type is known. Mark it discovered
without running the body. What the run would otherwise give, and how it is kept:
- return type: the declared one (already wins today, see `hasExplicitReturnType`);
- captures: none, by the conditions above;
- `extraFieldsInThisContext`: only for `allocateVarsInContextThis` (excluded);
- nested functions/classes/generic instances discovered as a side effect: they are discovered again when the
  real run reaches them (the same path a function without a dry run takes). The step is accepted only if
  objects stay byte-identical on the suite and golden_line; a case that differs narrows the conditions.
The exact list of conditions is the builder's to settle from the code, starting from the ones above.

**1a-ii. The discovery pass skips bodies it needs nothing from** (my call, 2026-12-06: the discovery pass is a dry
run too, and the user's direction was that dry runs need no MLIR generation). For the same functions as 1a, the
discovery pass registers the prototype and does not generate the body. What the discovery pass may still need
from a body (nested classes and functions it declares, generic instances it reaches, globals it reads, anything
`processStatements` retries on) must come from the real pass or be proved unneeded; byte-identical objects and
unchanged diagnostics are the gate, and a case that differs narrows the conditions. This is the larger saving
of 1a (one whole body generation out of three) and the riskier half: land 1a first, then 1a-ii.

**1b. Cache the per-loop and per-condition tree walks.** `collectLoopWrites` results keyed by the loop's AST
node (and the parts list) for the life of the `MLIRGenImpl`; `collectElseSafeCases` likewise where its result
depends only on the AST (where it depends on `conditionValue` or the symbol table, cache the AST part only).
Nested loops then walk each body once. Generic instances re-generate the same AST with other type arguments:
the cache must hold only facts that do not depend on types.

**1c. Cheap locations in dry runs.** Scope (my call, 2026-12-06): the function-level dry runs whose diagnostics
are thrown away (`discoverFunctionReturnTypeAndCapturedVars`, `evaluate`) and generic instantiation dry runs.
Not the module discovery pass: when it fails, its postponed diagnostics are printed
(`outputDiagnostics(postponedMessages, notResolved)`), so its locations must stay exact. `loc()` takes no
`GenContext`, so the switch is state on `MLIRGenImpl` set for the extent of such a run. In those runs `loc()` returns a cheaper location (one per AST node, made
once and cached by node, or the function's location) instead of building and fusing a `FileLineColRange` each
time. Where a dry run keeps a location (`outerVariableUses`, postponed messages, anything that reaches a
diagnostic), it must still be the exact one: the builder finds those uses and either keeps exact locations
there or recomputes them in the real run. Diagnostics must be unchanged (the suite's expected-error tests check
them).

**1d. Re-measure.** After 1a-1c, rerun `--mlir-timing` and the sampler on golden_line_sound.ts and the shape
benchmarks (`shapes.ps1`), and golden_line JIT cold / edit-one-file. Write the numbers into
`docs/compile-time-work.md`. This decides phase 2.

### Phase 2: a type-only path for the hottest remaining shapes

Started only if 1d shows dry-run work (return-type dry runs, the discovery pass, `evaluate`, generic dry runs)
still above a quarter of MLIR generation on the JIT edit-one-file run (threshold: my call, 2026-12-06). Not an alternative type checker: a
narrow, opt-in fast path for shapes the profile names (likely simple expression types for `evaluate`, and
return types of short bodies whose returns are all of one simple form). Rules:
- It answers only when sure, otherwise falls back to the dry run.
- A check mode (environment variable, like `TSLANG_JIT_DECLS_CHECK`) runs both and reports any disagreement;
  the whole suite and golden_line run in that mode before it is on by default.
- Its scope is written down in the PR from the 1d profile; this document does not fix it.

## Verification (every step)

- Full `ctest -C Release` green (10,597 tests today).
- Objects byte-identical for the suite's compile tests and for golden_line's 43 files at JIT jobs 1 and 16
  (fill cold caches with `--jit-cache-dir` at each job count and compare the `object` hashes in each `.deps`), `--di` included.
- `--mlir-timing` before and after, on golden_line_sound.ts and `shapes.ps1`, in the PR description.

## Left to the builder

- The exact skip conditions of 1a, from the code.
- Cache keys and lifetimes in 1b, and which parts of `collectElseSafeCases` depend only on the AST.
- How 1c makes cheap locations and where exact ones must stay.
- Order of 1a-1c by measured gain (1a, then 1a-ii, first is the proposal: they remove whole runs).
- Step 0: how to measure MLIR generation per file under the JIT cache.
