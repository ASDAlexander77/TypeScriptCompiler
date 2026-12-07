# Cheap Dry Runs (phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut the MLIR generation tslang throws away (dry runs, repeated tree walks, location building) so golden_line compiles faster under the JIT, with byte-identical objects.

**Architecture:** One code path stays: MLIRGen is not split. A function that a dry run can teach nothing (declared return type, no captures, top level) is no longer dry-run, and the module discovery pass no longer generates its body. Per-loop write scans and source locations are cached on `MLIRGenImpl`. Counters behind an environment variable make each saving testable.

**Tech Stack:** C++17, MLIR/LLVM 23, CMake/ctest, PowerShell scripts; tslang MLIRGen (`tslang/lib/TypeScript/MLIRGen*.cpp`, `MLIRGenImpl.h`).

**Spec:** `docs/superpowers/specs/2026-12-06-cheap-dry-runs-design.md`

## Global Constraints

- Objects byte-identical to the baseline compiler's for the suite's compile tests and golden_line's 43 files at JIT jobs 1 and 16, `--di` included, unless a task says otherwise and why.
- Diagnostics unchanged: text, location and order (the suite's expected-error tests).
- Full `ctest -C Release -j 16` green in `__build/tslang/windows-msbuild-2026-release` (10,597 tests on 2026-12-06).
- Caches live on `MLIRGenImpl` (one per file under the JIT cache, PR #1138), never process-wide or static.
- Linux CI builds MLIRGen with `-fno-exceptions`: no try/catch/throw.
- Build: `cmake --build . --config Release --target tslang -- /m:8` from PowerShell (Git Bash mangles `/m:8`).
- Golden_line is `I:\native_ts_graphics\examples\golden_line\golden_line.ts`; run it as `run_jit_golden_line.bat` does (`--shared-libs=build-release-own/bin/donut_interop_shared.dll --shared-libs=build-release-own/bin/nri_interop.dll`), with `--default-lib-path=I:/tslang` when compiling a file on its own.
- Baseline compiler for comparisons: a copy of `bin/tslang.exe` built before any code change, saved to `__build/baseline/tslang.exe` in Task 0.

## Review Focus

1. A function with a declared return type that contains an arrow capturing its locals: the arrow's captures must still be found (the outer function skips its own dry run, the arrow does not). Test in Task 1.
2. A method of a class declared inside a function, and a generator or async function with a declared type: they must keep their dry run. Test in Task 1.
3. A declared-return function whose body has a type error: the same message at the same place, in the same order relative to other errors, once its discovery-pass body is skipped. Test in Task 2.
4. Code the compiler parses from its own TypeScript text (`parsePartialStatements` helper sources) next to user code at the same offset: cached locations must not mix the two files. Test in Task 4.
5. A loop nested in a loop, both writing a narrowed variable, inside a generic function instantiated with two type arguments: the loop-write cache must give the same narrowing in both instances. Test in Task 3.

---

### Task 0: Baseline, counters and comparison scripts

**Files:**
- Modify: `tslang/lib/TypeScript/MLIRGenImpl.h` (counter struct + print at the end of generating a main source)
- Create: `tslang/benchmarks/compile-time/compare-objects.ps1`
- Create: `tslang/benchmarks/compile-time/jit-golden-line.ps1`
- Create: `tslang/test/tester/tests/dry_runs_stats.ts`
- Create: `tslang/test/tester/mlirgen-stats.cmake`
- Modify: `tslang/test/tester/CMakeLists.txt` (add `test-mlirgen-stats`)

**Interfaces:**
- Produces: `struct MLIRGenStats { uint64_t returnTypeDryRuns, discoveryBodies, loopWriteWalks, locComputed, locCacheHits; }` member `stats` of `MLIRGenImpl`; when env `TSLANG_MLIRGEN_STATS=1`, one line to stderr per generated main source: `mlirgen-stats: returnTypeDryRuns=<n> discoveryBodies=<n> loopWriteWalks=<n> locComputed=<n> locCacheHits=<n>`.
- Produces: `compare-objects.ps1 -Baseline <exe> -New <exe> [-Models gc,own] [-Di]` compiles every `tslang/test/tester/tests/*.ts` that the baseline compiles without error to `--emit=obj` (with `--default-lib-path` of the build's lib) with both compilers into two folders and prints `identical <n>` / `differs <file>` lines; exit 1 on any difference. Golden_line mode `-GoldenLine` fills two `--jit-cache-dir`s at `--jit-jobs=1` and `16` per compiler and compares the `object <hash>` lines of every `.deps`.
- Produces: `jit-golden-line.ps1 -Exe <exe> [-Runs 3]` prints the median seconds of (a) cold start (cache dir emptied) and (b) edit-one-file (touch a comment in a copy of `golden_line.ts`, every module cached), each with `--mlir-timing`, and the "MLIR generation" line summed over files.

- [ ] **Step 1: Save the baseline compiler.** Before any code change, build the `cheap-dry-runs` branch as it is (main plus these docs, so the same compiler as main) and copy `bin/tslang.exe` to `__build/baseline/tslang.exe`.
- [ ] **Step 2: Write `dry_runs_stats.ts`:** five top-level functions with declared return types; one class at top level with two methods with declared types; one function without a declared return type; one declared-return function holding an arrow that captures a local; one generator `function* g(): Generator<number>`; a `main()` calling all of them and printing `done.`.
- [ ] **Step 3: Write `mlirgen-stats.cmake`** (pattern of `own-facts-248.cmake`): runs `tslang --emit=jit dry_runs_stats.ts` with `TSLANG_MLIRGEN_STATS=1`, requires `done.` and parses the stats line into variables; asserts are passed in as `-DEXPECT_RETURN_DRY_RUNS_MAX=<n>` etc. so later tasks only tighten the numbers in CMakeLists. Register `test-mlirgen-stats` with today's counts as the maxima (read them in Step 5).
- [ ] **Step 4: Implement `MLIRGenStats`**: increment `returnTypeDryRuns` at the top of `discoverFunctionReturnTypeAndCapturedVars` (after the `getDiscovered()` early exit), `discoveryBodies` in `mlirGenFunctionLikeDeclaration` before `mlirGenFunctionBody` when the run is the module discovery pass (Task 2 adds the flag; until then count every `genContext.dummyRun` body), `loopWriteWalks` per `collectLoopWrites` call from `unnarrowWrittenInLoop`, `locComputed` per `locWithoutScope` call. Print as specified when the env var is set.
- [ ] **Step 5: Build, run `ctest -C Release -R test-mlirgen-stats`**, note the counts; set the CMakeLists maxima to them. Expected: PASS.
- [ ] **Step 6: Write and dry-run the two scripts.** `compare-objects.ps1 -Baseline __build/baseline/tslang.exe -New bin/tslang.exe -Models gc,own` → all `identical`, exit 0. `-GoldenLine` → identical. `jit-golden-line.ps1 -Exe __build/baseline/tslang.exe` → record the baseline numbers in the commit message.
- [ ] **Step 7: Commit** `MLIRGen: counters behind TSLANG_MLIRGEN_STATS; object comparison and golden_line JIT timing scripts`.

### Task 1: Skip the return-type dry run where it learns nothing (spec 1a)

**Files:**
- Modify: `tslang/lib/TypeScript/MLIRGenFunctions.cpp` (`mlirGenFunctionPrototype`, around `detectReturnType`, ~line 852)
- Modify: `tslang/lib/TypeScript/MLIRGenImpl.h` (declaration)
- Modify: `tslang/test/tester/CMakeLists.txt` (tighten `test-mlirgen-stats`)
- Test: `tslang/test/tester/tests/dry_runs_stats.ts`

**Interfaces:**
- Consumes: `MLIRGenStats` (Task 0).
- Produces: `bool MLIRGenImpl::discoveryTeachesNothing(FunctionLikeDeclarationBase functionLikeDeclarationBaseAST, const FunctionPrototypeDOM::TypePtr &funcProto, const GenContext &genContext)`. True only when all hold: `functionLikeDeclarationBaseAST->type` is set; not a generator, not async (no `GeneratorNext` internal flag either); kind is FunctionDeclaration, MethodDeclaration, Constructor, GetAccessor or SetAccessor (not ArrowFunction / FunctionExpression); `!genContext.funcOp` for a function (not nested in a function) and, for a member, its class is not declared inside a function; `!funcProto->getIsGeneric()`; not `allocateVarsInContextThis` (`VarsInObjectContext` flag); not `genContext.evaluatingParameterDefault`. Task 2 reuses it.

- [ ] **Step 1: Write the failing expectation:** in CMakeLists set `EXPECT_RETURN_DRY_RUNS_MAX` for `test-mlirgen-stats` to the Task 0 count minus 7 (the five functions and two methods). Add to `dry_runs_stats.ts` a function inside `main` with a declared return type, holding an arrow that captures one of its parameters, and print the arrow's result: the expected output line is fixed in the cmake check (`captured 5`).
- [ ] **Step 2: Run** `ctest -C Release -R test-mlirgen-stats` → FAIL on the dry-run maximum.
- [ ] **Step 3: Implement `discoveryTeachesNothing`** and use it in `mlirGenFunctionPrototype`: when it is true and the function is not yet discovered, set the prototype's return type from the declaration (as the real run would), `funcProto->setDiscovered(true)`, register the function type as the discovered path does, and skip `discoverFunctionReturnTypeAndCapturedVars`.
- [ ] **Step 4: Run** `test-mlirgen-stats` → PASS; then full `ctest -C Release -j 16` → all pass.
- [ ] **Step 5: Compare objects:** `compare-objects.ps1 -Models gc,own` and `-GoldenLine`, plus `-Di` → all identical. A difference means a missing condition: add it to the predicate, add a case reproducing it to `dry_runs_stats.ts`, rerun.
- [ ] **Step 6: Commit** `MLIRGen: no return-type dry run for a top-level function or method whose return type is declared (cheap dry runs 1a)`, with `jit-golden-line.ps1` before/after in the message.

### Task 2: The discovery pass skips those bodies (spec 1a-ii)

**Files:**
- Modify: `tslang/include/TypeScript/MLIRLogic/MLIRGenContext.h` (`GenContext`)
- Modify: `tslang/lib/TypeScript/MLIRGenModule.cpp` (`mlirDiscoverAllDependencies`, `genContextPartial`)
- Modify: `tslang/lib/TypeScript/MLIRGenFunctions.cpp` (`mlirGenFunctionLikeDeclaration`, body generation ~line 2358)
- Create: `tslang/test/tester/tests/dry_runs_error_order.ts`
- Modify: `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Consumes: `discoveryTeachesNothing` (Task 1), `MLIRGenStats::discoveryBodies` (Task 0).
- Produces: `bool GenContext::moduleDiscovery = false;`, set only on `genContextPartial` in `mlirDiscoverAllDependencies` and copied with `GenContext` (a fresh `GenContext{}` in `discoverFunctionReturnTypeAndCapturedVars` does not carry it).

- [ ] **Step 1: Write the failing tests.** Tighten `EXPECT_DISCOVERY_BODIES_MAX` by 7 for `test-mlirgen-stats`. Write `dry_runs_error_order.ts`: two top-level functions with declared return types, each with one type error (`const s: string = 1;` in the first, a call with a missing argument in the second), and an error at the top level after them. Register it as an expected-failure compile test whose expected output is the three messages as the baseline compiler prints them (capture them with `__build/baseline/tslang.exe` first and paste the exact text, locations included).
- [ ] **Step 2: Run both** → `test-mlirgen-stats` FAILS on the discovery-bodies maximum; the error-order test PASSES (baseline behaviour).
- [ ] **Step 3: Implement.** Add `moduleDiscovery`; set it in `mlirDiscoverAllDependencies`; count `discoveryBodies` only under it. In `mlirGenFunctionLikeDeclaration`, when `genContext.moduleDiscovery && discoveryTeachesNothing(...)`, register the prototype and function op as today and return success without generating the body.
- [ ] **Step 4: Run** both tests and the full ctest → all pass. If error order changed, find the error the discovery pass used to print first (`outputDiagnostics(postponedMessages, notResolved)`) and narrow the skip so a failing body is still reported where it was; rerun.
- [ ] **Step 5: Compare objects** (gc, own, `-Di`, `-GoldenLine`) → identical; on a difference, narrow the conditions as in Task 1 Step 5.
- [ ] **Step 6: Commit** `MLIRGen: the discovery pass does not generate the body of a function whose prototype is complete (cheap dry runs 1a-ii)`, with timing before/after.

### Task 3: Cache the per-loop write scans (spec 1b)

**Files:**
- Modify: `tslang/lib/TypeScript/MLIRGenStatements.cpp` (`collectLoopWrites`, `unnarrowWrittenInLoop`, ~lines 2045-2200)
- Modify: `tslang/lib/TypeScript/MLIRGenImpl.h` (cache member)
- Create: `tslang/test/tester/tests/dry_runs_nested_loop_generic.ts`
- Modify: `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Consumes: `MLIRGenStats::loopWriteWalks`.
- Produces: member `llvm::DenseMap<const void *, std::pair<Node, std::shared_ptr<llvm::StringMap<llvm::SmallVector<LoopWrite>>>>> loopWritesCache;` keyed by the loop part's node pointer; the `Node` in the value keeps the node alive so a freed node's address is never reused for another. `LoopWrite` moves from a file-local struct to where the member can name it (MLIRGenImpl.h or a small header beside it).

- [ ] **Step 1: Write the failing tests.** `dry_runs_nested_loop_generic.ts`: a generic `function walk<T>(head: Node<T> | null): number` with a `while` holding a `for`, both writing the narrowed `p` (`p = p.next`), instantiated for `number` and `string`, printing both counts; register as a compile+JIT test with its expected output (run it with the baseline compiler first to get the exact lines). Tighten `EXPECT_LOOP_WRITE_WALKS_MAX` in `test-mlirgen-stats` to the number of distinct loop parts in `dry_runs_stats.ts` (add one nested loop there first so the count changes).
- [ ] **Step 2: Run** → the stats test FAILS; the generic test PASSES.
- [ ] **Step 3: Implement** the cache in `unnarrowWrittenInLoop`: per part, look up `loopWritesCache`, walk with `collectLoopWrites` only on a miss (count only misses), merge the cached maps into the local `writes` as today.
- [ ] **Step 4: Find the other repeated tree walks.** Temporarily (not committed) count `FilterVisitorAST::visit` calls by caller (a `static thread_local` map keyed by `__FUNCTION__` passed from each call site) on golden_line_sound.ts; list the top five in the commit message. Cache any whose result depends only on the AST the same way (key by node, pin the node). Leave `collectElseSafeCases` alone: it generates MLIR whose result depends on types (spec 1b).
- [ ] **Step 5: Run** the tests, the full ctest, and the object comparisons → all pass/identical.
- [ ] **Step 6: Commit** `MLIRGen: each loop's written names are found once per node (cheap dry runs 1b)`, with timing.

### Task 4: Cache source locations by position (spec 1c, exact form)

The spec leaves how to make locations cheap to the builder. Caching the exact location by file and position keeps every location exact, so it applies to every pass, the discovery pass included, with no risk to diagnostics or `--di`.

**Files:**
- Modify: `tslang/lib/TypeScript/MLIRGenImpl.h` (`locWithoutScope`, `loc2Fuse`, ~lines 24047-24110; cache member)
- Create: `tslang/test/tester/tests/dry_runs_helper_locations.ts`
- Modify: `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Consumes: `MLIRGenStats::locComputed`, `locCacheHits`.
- Produces: member `llvm::DenseMap<std::tuple<const void *, const void *, int>, mlir::Location> locationCache;` keyed by (source file object, interned file-name `StringAttr` storage pointer, start position), plus `llvm::SmallVector<ts::SourceFile> locationCacheFiles;` pinning every source file a key names so its address is not reused. `locWithoutScope` looks up the cache before `loc2Fuse`; `locFuseWithScope` and `combine(overwriteLoc, ...)` stay outside the cache (they depend on the scope and the overwrite, not on the position).

- [ ] **Step 1: Write the failing tests.** Tighten `test-mlirgen-stats`: `EXPECT_LOC_CACHE_HITS_MIN=1`. `dry_runs_helper_locations.ts`: user code that makes the compiler parse its own helper text (a construct that goes through `parsePartialStatements`; find one by grepping its callers, e.g. a `for...of` over a string or a `using`) and has an error at the same character offset in the user file as a helper node's offset; expected output = the baseline compiler's exact error line (file name and line/column of the user file).
- [ ] **Step 2: Run** → the stats test FAILS (no hits); the location test PASSES.
- [ ] **Step 3: Implement** the cache in `locWithoutScope` for both branches (helper source and main source), counting hits and computes.
- [ ] **Step 4: Run** the tests and the full ctest → pass. Compare objects with `-Di` (debug info carries every location) and without, gc and own, and `-GoldenLine` → identical.
- [ ] **Step 5: Commit** `MLIRGen: a source location is built once per file and position (cheap dry runs 1c)`, with timing.

### Task 5: Re-measure and decide phase 2 (spec 1d)

**Files:**
- Modify: `docs/compile-time-work.md` (new section "Cheap dry runs, phase 1 (2026-12)")

- [ ] **Step 1: Measure.** `jit-golden-line.ps1` with the baseline and the new compiler (cold and edit-one-file, MLIR generation summed); `--mlir-timing` and `profile.ps1` on golden_line_sound.ts compiled alone; `shapes.ps1`.
- [ ] **Step 2: Compute the phase-2 gate:** share of MLIR generation still in dry-run work (return-type dry runs, the discovery pass, `evaluate`, generic dry runs) on the edit-one-file run, from the sampler's inclusive percentages of `discoverFunctionReturnTypeAndCapturedVars`, `mlirDiscoverAllDependencies`, `evaluate`, and the generic instantiation dry runs, scaled to the timing's MLIR-generation line.
- [ ] **Step 3: Write the section:** the before/after table, whether the one-third target was met, the gate value, and the decision: phase 2 starts if it is above a quarter (spec), with the hottest remaining shapes it would cover.
- [ ] **Step 4: Commit** `docs: cheap dry runs phase 1 results`.
