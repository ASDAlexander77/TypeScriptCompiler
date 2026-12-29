# Compile-time work: state and how to carry on

Working notes for the compile-time optimisation of tslang itself, started 2026-11-15. Read this to
pick the work up in a new session. User-facing numbers are in [performance.md](performance.md#compile-time).

## 1. Where it stands

The compiler took a time that grew much faster than the source for several kinds of program. Each
case had the same root: something done once per global, call or class that scanned the whole
module. The fixes replace the scan with a table, and every table is checked against the scan it
replaces (section 4).

Merged:

| PR | What |
| --- | --- |
| #862 | The last global is found by scanning the module's top level, not every function body. `LLVMGlobalsIndex` for the LLVM lowering pass: names of LLVM globals and the last global of each kind. |
| #863 | The comdat table is first in the module. `--mlir-timing` works. |
| #864 | MLIR generation remembers each module's last global (`MLIRGenImpl::lastGlobalOfModule`). |

| #865 | `StackEscapeFacts` and `LLVMGlobalsIndex::lookupSymbol` look symbols up in tables; an enum's member dictionary is made once; bounded comdat tables; the symbols the lowering makes are tabled (`createSymbol`, `lookupOwnSymbolAs`: a miss is final only for names the lowering itself invents - the check caught `puts`, which MLIR's `cf.assert` lowering declares); `tslang/benchmarks/compile-time/` and this document. |

Not merged yet, branch `perf-compile-time-5`:

- **MLIR generation tables each module's symbols** (`symbolsOfModule`, `lookupModuleSymbol`,
  `pushFunction` in `MLIRGenImpl.h`). Every `theModule.lookupSymbol` of MLIR generation goes through
  it; a name that is not in the table is not in the module.
- **An exception's records are made once per type and module** (`mlirGenRttiForType`): a `throw`
  of a type already seen no longer has `MLIRRTTIHelperVC` look each record up by name and scan
  for the last global.
- MLIR generation of 2,000 interfaces: 3.1 s -> 1.0 s, and it now doubles with the source.
- **A block is split in one step** (`splitBlockOfSucceedingPattern` in `LowerToAffineLoops.cpp`)
  by the lowering of `if`, the loops, `switch`, labels and the returns. One function of 2,000
  `if`s: 1.7 s -> 0.9 s.

Figures, object file, no optimisation, `--no-default-lib`, Windows x64, Release compiler:

| Input | At the start | Now |
| --- | --- | --- |
| 2,000 classes of 5 lines | 99.9 s | 2.5 s |
| 8,000 classes | not measured (4,000: 19.7 s after #862) | 11.9 s |
| 2,000 instances of a generic class | 16.4 s | 6.0-7.0 s |
| 2,000 interfaces with a class and a use each | 10.9 s | 5.0 s |
| 2,000 classes overriding a base method | 3.3 s | 2.4 s |
| an enum of 2,000 members and a switch | 1.8 s | 0.3 s |
| 2,000 functions of 5 lines | 1.8 s | 1.7 s |

## 2. How to measure

**`--mlir-timing`** prints the time of each stage (MLIR generation, every MLIR pass, translation
to LLVM IR, LLVM optimisation, code emission) for any `--emit`. This is the number to trust.

**`tslang/benchmarks/compile-time/shapes.ps1`** generates 14 program shapes at growing sizes and
prints the time and the growth from one size to the next. Linear is about 2.0x for twice the
source; 3x and more means something quadratic.

```
pwsh tslang/benchmarks/compile-time/shapes.ps1                         # all shapes, n = 500, 1000, 2000
pwsh tslang/benchmarks/compile-time/shapes.ps1 -Only interfaces -Stages   # which stage grows
```

**`tslang/benchmarks/compile-time/profile.ps1 <file.ts>`** samples call stacks of the Release
compiler (relinked with symbols into `out/`, the build directory untouched) and prints the hot
functions. Use it to find the code inside a stage, not to compare stages: it takes fewer samples
where stacks are deep, and it once showed a lookup at 31% that was 5% of the wall time. A
per-function pass runs on a worker thread; pass `-Flags --mlir-disable-threading` to see it.

The suite's largest test is 1,500 lines and shows none of this. Only generated inputs do.

## 3. What is left, with the cause of each

All 14 shapes of `shapes.ps1` grow 1.7-2.3x from n = 1,000 to 2,000, which is linear: timings of
the larger inputs move by 10-15% between runs on the development machine.

**One very large function** (n `if` statements): 0.86 s at 2,000, 1.8 s at 4,000, 4.8 s at 8,000,
11.2 s at 16,000 (it was 6.9 s and 21.7 s at the last two). The lowering pass is linear now; from
4,000 to 8,000 `TypeScriptToLLVMLoweringPass` and the canonicalizer grow about 3x (0.28 -> 0.82 s
and 0.26 -> 0.79 s). Not looked at.

**Seen while testing, not from this work:** `tslang --emit=llvm --no-default-lib -mm=own
tslang/test/tester/own/own_field_chain_let.ts` ends with an access violation about once in 300 to
500 runs, with the compiler from before #862 as well.
**Block splits under the conversion driver.** `rewriter.splitBlock` moves the rest of the block
one operation at a time and records each move for undo (`RewriterBase::splitBlock` with a
listener; `MoveOperationRewrite` in MLIR's `DialectConversion.cpp`). The patterns that cannot fail
after the split call `Block::splitBlock` instead, which the driver does not hear of: if the
conversion fails and is undone, the block stays split and the function is not valid, but the pass
has failed and nothing uses it (checked: a setter-less property assignment after an `if` gives
the same error and exit code). `TryOpLowering` still uses `rewriter.splitBlock`, as do the
patterns of `LowerToLLVM.cpp`.

Even `Block::splitBlock` sets the parent of every operation it moves, so n splits of one block
were n^2/2 pointer writes (25% of the samples at 8,000 `if`s). So the function's own blocks are
split before the conversion (`splitFunctionBlocksAhead`): after each operation whose lowering
splits, from the last of a block to the first, each part ending in a `cf.br` to the next (the
driver walks blocks in dominance order, so they must be linked). The pattern of such an operation
(`TSFunctionContext::splitAhead`) erases the branch and takes the block it went to as its
continuation. Only the function's own blocks: the patterns of the operations around a nested
region take it as it was generated.

**Not looked at:** `OwnedReturnConsumptionPass` and `BorrowFactsExportPass` showed 4-5x growth on
some shapes but small absolute times (0.2 s); the canonicalizer runs grow 2.3-2.6x; `-mm=rc` and
`-mm=own` were only timed on classes; no shape uses the default library; nothing was measured on
Linux.

## 4. The rules that keep the tables honest

Every table answers a question a scan used to answer, and must give the same answer.

- **`TSLANG_VERIFY_LLVM_GLOBALS_INDEX=<file>`** makes the compiler ask the scan too, append any
  difference to the file and use the scan's answer. It covers `LLVMGlobalsIndex` (global lookup,
  last global, symbol lookup), `lastGlobalOfModule`, `symbolsOfModule` and `mlirGenRttiForType`. After a change to any of them: run the
  whole suite with it set, and the file must not exist afterwards. It has caught two wrong
  versions that the plain suite's IR comparison would also have shown, and one (`puts`) that it
  would not have.
- **LLVM globals** made during the conversion go through `LLVMCodeHelperBase::createGlobal`;
  other symbols through `LLVMGlobalsIndex::createSymbol`. A grep for `create<LLVM::GlobalOp>`,
  `create<LLVM::LLVMFuncOp>` and `create<func::FuncOp>` under `LowerToLLVM` should find only the
  wrappers and the code that runs after `applyFullConversion`.
- **Rollback.** The conversion driver erases what a failed pattern created. The index is the
  conversion's listener (`notifyPatternEnd` arrives when a pattern fails, in MLIR 22.1.8) and
  forgets its pointers when a pattern that created something fails. Pointers to symbols that
  existed before the conversion are safe until it ends.
- **A miss is final only for the lowering's own names.** MLIR's patterns create symbols too.
- **In MLIR generation** the remembered global of a module is dropped where a global or a module
  is erased, for dummy-run globals, and around `MLIRRTTIHelperVC` (`RttiGlobalsScope`), which
  makes globals itself.
- **The table of a module's symbols** (`symbolsOfModule`) hears of a function at `pushFunction`,
  the only way one enters a module, and of a global at `createGlobalVariable`. A name with no
  operation in it is looked up by the scan: a global of a dummy run (erased unseen), and two
  symbols of one name. The globals `MLIRRTTIHelperVC` makes are not heard of, so the table is
  dropped, and made again by a scan, when a call of the helper added to the module
  (`mlirGenRttiForType`, the one place it is called from). Under the check the helper is still
  called for a type it was called for, and must add nothing.
- A cheaper comparison inside a scan does not help: the cost is walking the operation list.

## 5. Verifying a change

1. Build Release: `cmake --build . --config Release --target tslang -- /m:6` in
   `__build/tslang/windows-msbuild-2026-release`.
2. `shapes.ps1` for the shapes touched, before and after.
3. The suite with the check: clear `DEFAULT_LIB_PATH`, `GC_LIB_PATH`, `LLVM_LIB_PATH`,
   `TSLANG_LIB_PATH`, `TSLANG_HOME`; set `TSLANG_VERIFY_LLVM_GLOBALS_INDEX`; `ctest -C Release -j 10
   --timeout 300`. Then the suite without it.
4. Compare LLVM IR with a compiler from before the change (`--emit=llvm`, default options,
   `--opt --opt_level=3`, `--mm=rc`) on the largest tests. The output is the same from run to run;
   a compiler before RelocateConstantPass kept program order put the constants of a function with more than 16 of them (and the
   globals made for them) in another order on each run - `00param_assigned_owned.ts` showed it.

Known on the development machine: `test-borrow-facts-*` (5 tests) fail because the build cache's
`CMAKE_AR` names an MSVC toolset that is no longer installed. They pass when their commands are
rerun with the installed `lib.exe`; a CMake reconfigure fixes it.

Not done for any of this work: a Linux build, and a run of the suite with a Debug-built compiler.
The test workflows do not run on pull requests, so nothing checks Linux until one is started by
hand.

## 6. Cheap dry runs, phase 1 (2026-12)

Design: [2026-12-06-cheap-dry-runs-design.md](superpowers/specs/2026-12-06-cheap-dry-runs-design.md); plan:
[2026-12-06-cheap-dry-runs.md](superpowers/plans/2026-12-06-cheap-dry-runs.md). A function body was generated
up to three times: a return-type dry run (`discoverFunctionReturnTypeAndCapturedVars`), the module discovery
pass (`mlirDiscoverAllDependencies`) and the real pass. Phase 1:

- **1a.** No return-type dry run for a top-level function or method whose return type is declared and that
  holds no nested function, class or `arguments` (`discoveryTeachesNothing`, MLIRGenFunctions.cpp).
- **1a-ii.** The discovery pass does not generate such a function's body (`GenContext::moduleDiscovery`).
- **1b.** Each loop's written names, a body's assigned names and the nested-function scan are found once
  per node (`loopWritesCache`, `assignedNamesCache`, `holdsNestedCache`).
- **1c.** A source location is built once per file and position (`cachedLocation`).

Every step was checked with byte-identical objects (gc and own, plain and `--di`, 2,235 files,
`compare-objects.ps1`) and identical golden_line JIT caches against a build of the step before. Two
differences from main were accepted (user, 2026-12-06): the order of a few functions in the object, and the
errors of a program whose skipped body has an error. The discovery pass used to stop at the first failing
body; now the real pass reports the errors, so knock-on messages differ (one more for `return this.nope`
in a method, one fewer for `for (const v of n)` over a number; in the tsc compiler-tests sweep another
error comes first in 6 of 2,669 failing tests; no new crash, one crash became an error).

`TSLANG_MLIRGEN_STATS=1` prints counters and, since 1d, the wall time of MLIR generation split into dry-run
work (the discovery pass, return-type dry runs, `evaluate`), parsing (`loadSourceBuf`) and the rest, charged
to the innermost: an import parsed or generated for real inside a discovery pass is not dry-run time. The
type-only dry runs of generics (`getLiteralType`, the generic-argument paths of MLIRGenGenerics.cpp) are
counted as the rest, so the dry-run figure is a lower bound.

Before (main, 46429dc) and after (6b67375), Windows x64, Release compiler:

| | main | phase 1 | |
| --- | --- | --- | --- |
| golden_line_sound.ts, MLIR generation, single-threaded, best of 7 (`mlirgen-min.ps1`) | 1.280 s | 0.886 s | -31% |
| golden_line JIT cold, 16 jobs: wall / MLIR generation (two interleaved rounds, median of 3 each) | 7.27-8.13 / 5.22-5.37 s | 6.93-7.28 / 3.69-3.88 s | MLIR generation -29% |
| golden_line JIT, one file edited: wall / MLIR generation | 3.57-3.66 / 2.20-2.27 s | 3.59 / 2.14-2.17 s | -4% |
| shapes, n = 2,000 (`shapes.ps1`): functions, classes, interfaces, inheritance, generics | 1.84, 4.64, 8.76, 4.40, 12.51 s | 1.61, 4.36, 8.40, 3.86, 11.87 s | -4% to -22% |
| shapes, n = 2,000: arrays, object literals, calls, try/catch | 1.47, 0.48, 0.45, 0.91 s | 1.14, 0.38, 0.38, 0.82 s | -10% to -22% |

The spec's target, a third off MLIR generation, is nearly met where whole modules are compiled (-29% to
-31%) and not met on the edit-one-file run (-4%). Wall time of the cold JIT run moves by half a second
with the machine's load, more than its gain; MLIR generation is the steadier number. The classes,
interfaces and inheritance shapes grow 2.7-3.0x from n = 1,000 to 2,000 with both compilers (section 3
says 1.7-2.3x): not from this work, not looked at.

**Phase-2 gate** (edit-one-file run, `TSLANG_MLIRGEN_STATS`, two runs): of 2.17 s of MLIR generation,
dry-run work 0.57 s (26%), parsing 1.06 s (49%), real generation 0.46 s. The file still has 1,704
return-type dry runs and 1,577 discovery-pass bodies: functions with inferred return types or nested
functions, which 1a does not skip. golden_line_sound.ts compiled alone: dry runs 0.37 s of 0.91 (41%),
parsing 0.36 s.

The dry-run share is above the spec's quarter, so phase 2 (a type-only path for what dry runs still
learn) qualifies, by one point. Parsing was twice as large on the same run, and was looked at first.

**Parsing on the edit-one-file run (2026-12).** The program's compile parsed every module the cache
declares whole, twice, and the `.d.ts` files each references again for each: 338 parses, 6.6 MB, 0.93 s.
Once by `libraryHoldingModule`, which reads the imports of every module reached to find a library holding
one; once by `mlirGenIncludeDeclarations`, for the module's `/// <reference>` list. Now a module the cache
declares has its imports and libraries from its manifest (`compileOptions.moduleDeclarations`), and its
references from the comments at the top of its text (`loadImportReferences`, `leadingCommentsLength`); a
referenced file is parsed once for both passes (`parsedReferences`) and not at all when generated already.
`TSLANG_MLIRGEN_STATS` counts `filesParsed`; `test-jit-cache-references`.

| golden_line JIT, one file edited, 16 jobs | before | after |
| --- | --- | --- |
| files parsed by the program's compile | 338 | 42 |
| parsing | 1.06 s | 0.13 s |
| MLIR generation | 2.17-2.29 s | 1.03-1.10 s |
| wall | 3.52-3.64 s | 2.33 s |

The edited program's object and every cached object are the same as before (jobs 1 and 16). Still
parsed whole on every recompile, outside the program's compile: each file once, in parallel, to order
the compiles (`scanImports` in importscan.cpp).

## 7. Cheap dry runs, phase 2 A: void without a dry run (2026-12)

`discoveryTeachesNothing` also takes a function, constructor, method or setter with no declared return type
whose body has no `return <value>`: void, with no return-type dry run and no discovery-pass body. Members of
`@value` classes now qualify too (they were left out by the class-type test; golden_line's interop classes
are all `@value`, 300 of `App`'s members alone). `TSLANG_CHECK_DRY_RUN_SKIP=1` has each skipped dry run after
all and errors if it finds a result, a capture or a field: the whole suite run that way found none.
`TSLANG_MLIRGEN_STATS=2` names each dry run and what it found.

With more bodies left to the real pass alone, several things the discovery pass had been doing for it came
to light. Each was already reachable in phase 1 by declaring `: void` on the function, and is fixed for both:

- a failed generation reported no warnings (they were printed from the discovery pass): `f(1)` of
  `f<T extends string>` lost its "does not satisfy the constraint" (`outputDiagnosticsOnFailure`);
- a generic class's shared static field first made inside a dry run lost its name with the dry run's scope
  of `fullNameGlobalsMap`, and was generated twice (`sharedGenericStaticDeclarations`);
- an `any` to interface cast asked only the classes that had a vtable for the interface when it was made; one
  given the interface by a later body is now found at the end of the module, and the cast made again
  (`refreshAnyToInterfaceCasts`);
- an instance of a generic that calls itself (`fib(n - 1)` in `fib<si32>`) found `s32 | undefined` when no
  dry run around it had it discovered again: the dry run is run again with the type found
  (`unresolvedReruns`);
- a class first made by the real pass called its own virtual members with slot -1 (its methods are made before
  its vtable): set once the module is generated (`assignPendingVirtualIndexes`);
- an instance of an exported generic class was exported by the module that made it
  (`@dllimport class M.Box<number>` in its declarations).

Objects against the phase-1 build: 2,209 of 2,235 identical (gc and own); the rest differ in the order of
ops and global constructors, in the generator field `i@8019` now `i` (a generator's local was renamed for a
local of the function that made its class first, see the -mm=own fix in the same PR), and in the
`any` to interface case above. golden_line: one of 59 objects differs, by constructor priorities alone.

| golden_line JIT, one file edited, 16 jobs | phase 1 | phase 2 A |
| --- | --- | --- |
| MLIR generation | 1.03-1.10 s | 0.95-0.96 s |

Found by CI after it went in: a generic class whose first instance a dry run *of the real pass* makes
(`function mk<T>(xs: T[]) { return new Holder(xs); }` called from a `main` that now has no discovery body)
was generated into the module there, its globals' names left with the dry run's scope, and generated again by
the real body: "redefinition of symbol named 'Holder<si32>..rtti'". Such a dry run now generates it for real
(`dry_runs_class_first_in_dry_run.ts`). And the cast made again at the end of the module was given the last
function's debug scope (`--di`: "!dbg attachment points at wrong subprogram").

## 8. Cheap dry runs, phase 2 B: cached imports declared once (2026-12)

`TSLANG_MLIRGEN_STATS=1` now gives `declaredModules=d/r declarationSeconds=d/r`, the modules the JIT cache
declares (`mlirGenIncludeDeclarations`) and the time in it, by pass (discovery/real). On a golden_line edit it
was 0.33 s in discovery and 0.31 s in the real pass, of 0.97 s: each pass made the same declarations of the
same text. Parsing that text is 0.04 s a pass; the rest is generating the classes (a field of `Map<s32, s32>`
generates the default library's Map), interfaces and functions it declares.

`predeclareCachedImports` declares them once, before the discovery pass, for real: the program's referenced
files first (the default library's declarations), then each top-level `import` the cache has declarations
for. What they declare is in the compile's maps and in the program's scope of `fullNameGlobalsMap`, which
both passes see; the discovery module starts with them in its `emittedFiles` (`predeclaredFiles`), and so
does the real pass, so neither declares them again. An import with nothing to read (no declarations, a
library, an ambient module) is left to the passes as before. `jit-cache-predeclare.cmake` checks
`declaredModules=0/1` on a warm run.

Also: a function with no body and no declared return type is void without a dry run (the methods of a class
the cache declares are printed so when they return nothing: 530 of an edit's 784 dry runs). It saved no
time, the dry run of a body that is not there being cheap, but it is one less thing a dry run is done for;
`TSLANG_CHECK_DRY_RUN_SKIP=1` on the golden_line edit checked 559 with no difference.

| golden_line JIT, one file edited, 16 jobs | phase 2 A | phase 2 B |
| --- | --- | --- |
| MLIR generation | 0.95-0.99 s | 0.65 s |
| return-type dry runs | 784 | 251 |

## 9. Cached declarations: only what the program reaches (2026-12)

After phase 2 B, declaring the cached modules was the largest part of an edit's MLIR generation: 0.37 s of 0.69.
Timed by statement (a temporary print, not kept), 0.30 s of it was the modules' declaration text and 0.07 s the
`.d.ts` files `donut.ts` references (1,162 functions of the interop library). Of the text, the declarations the
program cannot reach by name took about 0.15 s: 432 of 523 globals (`let`), 201 functions, 46 classes.

`findReachedDeclarations` (called by `predeclareCachedImports`) parses the declaration texts once, follows the
names from the program's identifiers (and its referenced files') through the statements they name, and the texts
are generated from those parses with the functions and globals never reached left out
(`reachedDeclarations`, `parsePartialStatements` with `filter`). Only those: no code of the program can call or read
a function or global it does not name, while an object of a class it never names can still reach it, as a base or
through `any`, so classes, interfaces, enums, type aliases, generics' texts and statements of no name of their own
(`export default`) are all generated. The names followed start from every file generated as source with the program:
the program, the files it references and those the declared modules reference (`loadImportReferences`). Everything
is generated when another way in could name what is left out, in any of those files: an import declared otherwise
(from source, or a dependency the cache does not declare), a re-export (`export ... from`), `import x = require()`,
a name given as a string (`import { "f" as g }`), a namespace import used other than as `ns.name` (an error today),
or `TSLANG_JIT_DECLS_ALL=1`. Only a text parsed to find them is filtered: one met later is generated whole.

Found on the way, and fixed: `import x from` of a module the cache declares, x not the default's own name, was
"can't resolve name: x" (the declarations declare `export default function f` as `function f`, and nothing said it
was the default). A module's declarations now start with `// @default f` (`DEFAULT_EXPORT_MARKER`), read with them
as loading its source reads `export default` (`defaultExportByFile`), and followed as a name the program reaches.

`TSLANG_MLIRGEN_STATS=1` prints `declarationsKept=kept/read`; `jit-cache-reached.cmake` checks a named, a default
(under another name), a namespace and a `__` import, a global on the heap, a file the program references naming what
it does not, and that a re-export keeps all.

Checked: six golden_line modules edited in turn, each recompile with `TSLANG_JIT_DECLS_ALL=1` and without: all 12
recompiled objects and `.decls` identical. A cold run declares nothing from the cache (each module compiles its
imports from source), and its 59 objects are identical too. The test's program, edited under none, gc, rc and own:
the same object with and without (8 of 12 declarations).

| golden_line JIT, one file edited, 16 jobs, 6 runs of each alternated | all declarations | reached |
| --- | --- | --- |
| declarations generated | 1,048 | 416 |
| MLIR generation, mean (min-max) | 0.686 s (0.673-0.706) | 0.653 s (0.624-0.731) |
| the program's compile, mean | 1.71 s | 1.65 s |

Less than the statements' times promised. Finding them costs 0.15 s of its own: loading the files the modules
reference (0.09 s, which declaring them did anyway and now takes from there), parsing the texts (0.05 s, the same)
and the walk of the program's and those files' names (0.016 s). What is left of declaring is the reached classes and
the referenced `.d.ts` files, which this does not touch.

**Classes (2026-12-07): first left out of the filter, then filtered.** Leaving out the classes the program does not name, but keeping every
class whose `extends`/`implements` names something reached (without that, a class the program gets as an interface
and casts from `any` fails at run time: "the class object has no vtable for interface", `jit-cache-reached.cmake`
leg 5), kept 370 of 1,048 on the golden_line edit. But the program's objects were not the same: besides the
`<Class>..size` comdat global each importer defines for every class it declares (nothing referenced the program's
copy), golden_line_sound.ts's `SoundEngine.survey` lost a dynamic path (an `.any_call` on a bound `Error` method, a
`strcmp` of a key and a thrown `TypeError`) that the full declarations and its compile from source both have:
420 instructions against 350.

Found (the same day): `BAKE_Baker`, a class of golden_line_bake.ts the program never names, has a field
`cache: Map<s32, s32>`. Declaring it instantiates `Map<s32,s32>`, whose methods throw an `Error`; that brings the
`any` run time's helpers for `Error`, `TypeError` and `RangeError` (`.unbox<Error>`, `.any_keys_…<Error>`, ...), and
`.any_keys<Error>` gives `Error.toString` to `any`: its adapter `.any_call_0_0<bound_func<Error, string>>` has its
address taken. `SpeculativeDirectCallPass` (transform.cpp) tests a call through a pointer against every function of
its type whose address is taken, and the adapter, `(box, args) => any`, has the LLVM type of every method with one
parameter (`Terrain.tunnelSpan(seg)` through its vtable slot): before each such call in the four functions, a test
"is it the adapter?" with the adapter's body inlined under it. The test never passes; all 19 functions found only in
the full object are that chain. So nothing the program does depended on the classes, and:

- `SpeculativeDirectCallPass` leaves out the `any` run time's helpers (`.any_*`), as it leaves out the runtime's own
  routines: they are reached only through a value of type any. They also crowded out real targets: with three
  adapters and two methods of the type, the methods were more than the pass tries (`speculative-any-adapter.cmake`).
- Classes are filtered: a class is declared when its name, or a name its `extends`/`implements` has, is reached. An
  interface or a class always declared does not reach its own name by being declared, so a class implementing an
  interface nothing reached names is left out (`jit-cache-reached.cmake` leg 5: Unused and Mute). A class
  reached names itself, so one extending it is kept; an interface name reached also reaches the interfaces
  extending it (`extendedBy`). Found on the way, and fixed: a cast from `any` to `I` of a class implementing
  `I2 extends I` failed, cached or not ("class 'Horn' does not implement interface 'Speaker'"): the cast asked only
  the classes naming `I` itself (`collectAnyToInterfaceClasses`), now those implementing an interface that is or
  extends it too (`00any_to_inherited_interface.ts`).

| golden_line JIT, golden_line.ts edited, 16 jobs, 6 runs of each alternated | all declarations | reached |
| --- | --- | --- |
| declarations generated | 1,048 | 370 |
| MLIR generation, mean (min-max) | 0.688 s (0.669-0.707) | 0.472 s (0.462-0.495) |
| the program's compile, mean (min-max) | 1.70 s (1.65-1.76) | 1.17 s (1.15-1.19) |

Objects, with and without `TSLANG_JIT_DECLS_ALL=1`: golden_line_sound.ts, golden_line_world.ts and
golden_line_plume.ts recompiled to the same functions, each of the same size. golden_line.ts's four
`GroundAndSkyPass` methods are larger without: a call through a pointer there is now tested against
`GroundAndSkyPass.onRender`, which it was not with every declaration, most likely because the functions of its type
the module defines (instances made for classes it does not reach) were more than `SpeculativeDirectCallPass` tries.
The difference is the pass's heuristic, not the program's behaviour.

Left too: the referenced `.d.ts` files of a cached module (0.07 s), generated as source.

## 10. The phase-2 gate measured again (2026-12-07)

After sections 6-9, measured as the gate was (section 6), with `TSLANG_MLIRGEN_STATS=1`:

| | MLIR generation | dry runs | parsing | the rest (declaring included) |
| --- | --- | --- | --- | --- |
| golden_line JIT, golden_line.ts edited, 16 jobs (three runs) | 0.50-0.52 s | 0.04 s (8%) | 0.13 s (25%) | 0.33 s (65%), declaring 0.14 s |
| golden_line_sound.ts alone, one thread | 0.90 s | 0.32-0.36 s (36%) | 0.36 s (40%) | 0.21 s (23%) |
| golden_line JIT cold, 59 compiles summed | 26.6 s | 7.35 s (28%) | 12.2 s (46%) | 7.0 s (26%) |

On an edit the dry runs are below the quarter the design set: the type-only path of phase 2 would not pay
there. Where whole modules compile (cold, or a module alone) they are 28-36%, and parsing is larger still.

What golden_line_sound.ts's 551 dry runs are (`TSLANG_MLIRGEN_STATS=2`):

- 166 of arrow functions (`.f_buildCab..afL820C33...`), 141 of them finding `number[]`: arrows passed to the
  mesh builders, `(a: number, b: number): number[] => [b0 + ux * a, ...]`. Their return type is declared; the
  dry run is for what they capture (`b0`, `ux`), which discoveryTeachesNothing never skips for an arrow. A type
  pass would not remove these: a scan of the names an arrow reads that are not its own would.
- 127 of the same two instances, `.math_max2<any>` (64) and `.math_min2<any>` (63), the helpers of
  `Math.max`/`Math.min`. Their return type is declared, but a generic instance always has its dry run, and in a
  discovery pass (dummyRun) a call without type arguments makes the instance again on every call: the shortcut
  that finds the instance made already (MLIRGenGenerics.cpp, instantiateSpecializedFunction) takes only calls
  with all their type arguments given, and the helpers are called with none (ensureSourceHelper).
- 85 of the default library's `__Array.*` and 191 others (Map<s32,s32>'s methods, `Array.of`, the program's
  functions with inferred return types).

So of what is left, the larger parts are not about types: the captures of arrows whose type is declared, and
instances made again in discovery passes. Parsing is the largest share where whole modules compile.

**Both fixed (2026-12-07, cheap dry runs phase 3).**

- A discovery pass reuses an instance made already whose type arguments were inferred, not only given
  (instantiateSpecializedFunction): its name is its type arguments, so it is the one the call would make. Not when
  the call is given an arrow whose types come from the instance (`map(a, (i) => i + 1)`), which is made after it
  (the first try took those too, and `00funcs_generic_arrow.ts` failed with "can't assign '() => void'").
- An arrow whose return type is declared has its captures found by a scan of its names (scanArrowCaptures): each
  name it reads that is not its own, resolved in the symbol table as its dry run resolves it
  (resolveIdentifierAsVariable), with the first read's location. Not an arrow with a function, a class, `this`,
  `super`, `arguments`, `typeof` in a type, JSX, `await` or `yield` in it, a local of its own that is also one
  around it, nor one in a generic's instance, an object literal's context or a module's block code. With
  `TSLANG_CHECK_DRY_RUN_SKIP=1` its dry run is had too and must find the same names and first reads: the whole
  suite run so finds none different. `TSLANG_MLIRGEN_STATS` counts `capturesScanned`.

| | before | after |
| --- | --- | --- |
| golden_line_sound.ts alone: return-type dry runs / dry-run time | 575 / 0.355 s | 269 / 0.275 s |
| golden_line JIT cold, 59 compiles: return-type dry runs / dry-run time summed | 9,858 / 6.34 s | 7,653 / 5.95 s |
| `dry_runs_stats.ts` (`test-mlirgen-stats`): return-type dry runs / discovery bodies | 36 / 22 | 12 / 10 |

Objects: every test file under gc and own, plain and `--di` (4,482 compiled), identical to the build before but
one: `40generics.ts` with `--di`, whose debug info had two `DISubprogram`s for each of two instances (one named
with the namespace, made by a discovery pass making the instance again) and has one now. golden_line's 59 cold
objects identical. A golden_line edit is not changed: its program has none of these arrows, and its dry runs were
8% already.

## 11. Parsing on a cold run (2026-12-10)

Section 10 left parsing as the largest share where whole modules compile (46% of a cold golden_line run). Timed per
file (a temporary print around each `parseSourceFile`, not kept), golden_line_sound.ts's compile parsed 108 files,
57 of them distinct: every module reached through its imports, and every file those reference, was parsed twice.

**The second parse.** `libraryHoldingModule` (does a shared library hold this import? asked before the import is
read) walks every module reached through the imports and reads their `import` statements. It parsed each one itself
(`loadIncludeFile`, with its referenced files), and the import parsed it again. It now takes the import's own parse
from `parsedImports`, or makes it there (`loadImportFile`), so the import finds it: one parse per file. Only read: a
parse already made may be one being generated (an import cycle), so it is not marked unprocessed. A module's
imports are now named from that module's directory, as generating it names them (`SourceFileScope`), not from the
importer's: the path each is parsed by is then the path its import gives (`moduleImportPaths`), and a parse shared so
has the same file name in its locations and debug info. A module only a cached module's manifest lists (no import
names it in this compile) is parsed on its own as before. `test-parse-once`: a main file, a module in a
subdirectory importing a sibling that references a `.d.ts` - four files, `filesParsed=4` (it was 7).

**Parsing was quadratic in a file's size.** Profiling `--emit=ast` on concatenated sources: 2.4 MB took 2.8 s,
9.4 MB 26 s, `memcpy` most of it. Every `(` of an expression is first tried as an arrow function's parameters; when
that fails the parser reports a diagnostic it then drops (`parseErrorAtPosition`), and `createDetachedDiagnostic`
took the source text by value: a copy of the whole file per failed try. By reference now: 9.4 MB in 5.7 s, the AST
dump identical. For golden_line's files (up to 190 KB) this is a few percent; it is what made large files slow. The
other copies of the text left (`safe_string(sourceText)`) are on syntax-error paths only. The profile is flat after
it: heap allocation of the nodes (`shared_ptr` each), nothing else above 3%.

| | before | after |
| --- | --- | --- |
| golden_line_sound.ts alone: files parsed / parse seconds (`TSLANG_MLIRGEN_STATS=1`) | 108 / 0.38 s | 57 / 0.22 s |
| golden_line_sound.ts alone: MLIR generation, best of 7 single-threaded (`mlirgen-min.ps1`, two rounds) | 0.788-0.794 s | 0.645-0.646 s |
| golden_line's 66 modules each compiled to an object, 16 at a time: files parsed / parse seconds summed | 5,396 / 19-30 s | 2,915 / 11-17 s |

(The parse seconds summed move with the machine's load, which other work changed between runs; each pair was
taken alternately.) The golden_line JIT run itself is timed in section 12.

Objects: golden_line's 66 modules under gc, plain and `--di`, and the 32 that compile under own with `--di`,
identical to the compiler before; every test file under gc and own with `--di` (2,315 compiled), identical.

**What is left of parsing on a cold run** is each compile parsing its imports from source: 2,915 parses for 66 files,
44 per compile. Parsing each file once per run needs either a parse shared between the compiles (they run on
threads of one process, each with its own MLIRContext; MLIRGen writes into the tree - `processed`, accessor members,
internal flags - so a shared tree must be copied or kept unwritten), or importers reading a module's declarations
instead of its source (the declarations-text route of the JIT parallel compile work, dropped once as slower cold).

## 12. One parse per file in a JIT run: the parses shared (2026-12-10)

USER DECISION (2026-12-10): of section 11's two ways, the parse shared between the compiles, not importers reading
declarations.

The JIT cache compiles each file on a thread of one process, each in its own MLIRContext with its own MLIRGenImpl.
`MLIRGenImpl::parseSourceText` (both places a whole file is parsed, `loadSourceBuf` and its referenced files) takes a
parse from a pool of the process when one is free: keyed by the file name the parse is made with and its text (size
and xxh3), so the top of a cached module (`loadImportReferences`, a different text) and a file changed are other
keys. A compile owns what it took until it ends: `~MLIRGenImpl` gives every parse it took or made back. A parse in use
is not in the pool, so two compiles never share a tree at once; at most as many copies of a file as compiles that
needed it at the same moment (16 jobs: up to 16).

Why a tree used by another compile is the tree this one would parse: MLIRGen writes into it as it generates it, and
those writes were already reused - by the next module of one compile, which takes an import parsed for an earlier
one (`loadImportFile`). The marks of what was generated are cleared (`markUnprocessed`); the rest (a class's computed
members made a static block, accessors, internal flags) comes of the tree alone and is made once. What reading a file
records outside the tree (`lowerDefaultExports`: its default export, its `export =`, the ambient modules it declares)
is kept with the pooled parse (`ReadFacts`) and recorded again in the compile that takes it; reading is not repeated,
as the tree is lowered already. Disabling that replay makes `test-parse-pool` fail (pool_b.ts imports pool_c.ts's
default under another name).

Only under the JIT cache (`compileOptions.jitCache`): no other compile shares a process. `TSLANG_NO_PARSE_POOL=1`
parses as before, to compare. `TSLANG_MLIRGEN_STATS` prints `parsesReused`. The pool is never freed (the run ends
after the program; a tree's parent links keep it anyway).

`test-parse-pool`: pool_main.ts imports pool_a.ts and pool_b.ts, both importing pool_c.ts, `--jit-jobs=1`: the four
compiles parse nothing (the run's first read of the program parsed the four files, and prints no stats line) and take
9 parses; without the pool they parse 9. `test-jit-cache-references` counts a file parsed or taken parsed.

golden_line, JIT cold, 16 jobs, shared libraries from `I:\powder_sandbox\external\native_ts_graphics\build-own\bin`
(native_ts_graphics' own were not built), three rounds each alternated:

| | wall | MLIR generation |
| --- | --- | --- |
| the compiler before section 11 | 11.4-11.8 s | 4.6-5.6 s |
| sections 11 and 12, `TSLANG_NO_PARSE_POOL=1` | 10.0-10.5 s | 4.0-4.1 s |
| sections 11 and 12 | 9.2-9.6 s | 3.2-3.5 s |
| one job: without the pool / with | 77.4 s / 68.4 s | 26.0 s / 18.1 s |

Objects: the 74 `.deps` `object` hashes the same with and without the pool at 1 and 16 jobs, and the same as the
compiler before section 11's.

What is left of a cold run's MLIR generation is each compile's own: discovery and the dry runs of its imports' bodies
(section 10), now with the parsing gone.

## 13. A cold run declares the modules finished earlier in it (2026-12-10)

USER DECISION (2026-12-10): after section 12, importers in a cold run read the declarations of a module compiled earlier
in the same run instead of generating it from its source - first making the two routes give the same object.

**The gate.** golden_line_sound.ts, the same source, compiled with its imports generated from their sources (a cold
run) and declared from their objects' declarations (an edit): the objects were not the same. Each function's code was
(llvm-objdump, relocation offsets aside); what differed:

- **The order of the functions.** The routes make the library helpers and instances at other moments. The JIT cache
  now puts a module's functions and globals in the order of their names before it emits the object
  (`sortModuleSymbols`, jitcache.cpp; unnamed ones after, in their order). JIT cache objects only. `__tslang_jit_image_start`
  stays first: it marks where the image starts for the unwind data, and moved, 37 JIT tests of exceptions crashed.
- **`<Class>..size` of the imported classes.** Generated from source, every class of an imported module had its size
  defined in the importer (a comdat), where the module's own object defines it; declared from the declarations,
  external. Now external in both (`mlirGenClassSizeStaticField`: a class generated in declaration mode, not ambient,
  not of a .d.ts; or of a module's declarations, `declaringCompiledModule`). Not a generic's instance (a name with
  `<`): each module that makes one defines it.
- **An instance's size nothing uses.** Generated from source, a class the importer never reaches still makes the
  instances its fields name (`Map<si32,si32>`), whose functions are linkonce and go, but whose size stayed. Dropped
  before the object is emitted when unused (`sortModuleSymbols`): a module that uses it has its own.
- **What only the source brings.** Declared from its declarations, a module gives only what the program reaches
  (section 9); from its source, everything - and a class nothing names, with a `Map<s32, s32>` field, brings the `any`
  helpers of `Error` (`.any_keys<Error>`, section 9's finding again). A file declared from finished modules has all of
  their declarations generated (`CompileOptions::declareAllModuleDeclarations`).

With those, golden_line's 74 objects are the same with the finished modules declared or not, at 1, 4, 8 and 16 jobs.

**The rule** (jitcache.cpp `finishedDeclarations`). On a cold run only (no module from the cache: those are declared
as far as the file reaches them, so a file mixing both would depend on the timing): a file whose every reached module
(the import graph the run read from the texts, `importGraph`) is done, each with the modules its declarations were
compiled against, declares them all from their objects' declarations; otherwise it compiles as before. All or none:
a file that declared some and generated others from their sources made a generic's instance twice
(`redefinition of symbol named 'Map<si32,si32>..instanceOf'`). `TSLANG_JIT_NO_FINISHED_DECLS=1` turns it off.
`test-jit-finished-decls`: three files at one job, objects the same with and without, a module declared.

**What nothing reaches (#2626, 2026-12-28).** The routes still leave different unused code in the module: an instance of
a library generic made in full on one is a declaration on the other. It showed in the object:

- LLVM's optimizer tested a call through a pointer against a function only that code named, which kept it. What nothing
  reaches is now dropped, and the symbols put in order, before the optimizer (`removeUnusedDefinitions`,
  `sortModuleSymbols`).
- A bound method's owner tag shared the descriptor of a box of its class, which names the key reader of `any` when the
  module has one. It has a descriptor of its own (`td_<hash>b_...`).
- Under rc and own, which calls get an unwind pad depended on every function whose address is taken; now on those
  something reaches (`UnwindReleasePass::reachedSymbols`).

`test-jit-cache-defaultlib-same-objects`: gc, rc and none, at 1, 2 and 8 jobs.

**What an entry depends on (2026-12-28).** A manifest lists the modules a file imports itself (`import`, loaded beside
it), every module it reaches (`iface`, the hash of what each exports), and where an import was looked for in vain
(`absent`: a file there now makes the entry stale). With `--export=none` or `--embed-declarations=false` the
declarations do not say all a module exports, so `iface` has the hash of its sources too. Under own the declarations
carry all of the module's own facts, as an object does, and files compiled again (TSLANG 259) go in the order of their
imports. (#2627, #2629-#2631, `test-jit-cache-imports-*`)

**The declarations file is `<file>.ts.<hash>.d.ts`** (was `<object>.decls`, `declarationsPath`): its text is
declarations, read as any .d.ts.

**What it gives, as expected small:** golden_line cold at 16 jobs, 20 of the 73 compiles declare their imports
(the others start before their imports are done: the biggest first); dry runs summed 12.6 -> 11.6 s, wall 8.3 ->
8.2 s. The program's compile, the longest, starts first and gains nothing.

## 14. Keys adapters of the Error classes taken from the default library (2026-12-28)

**The chain.** A program with one `throw new Error("x")` compiled most of the support code for `any`:

1. What is thrown may be caught as `any`, so its exception record has a function that boxes it.
2. The box's type descriptor names the class's keys adapter, `.any_keys_<hash><type>`: `e["name"]`, `"name" in e`,
   `Object.keys(e)`.
3. The adapter uses the helpers that make text of an `any`, read its keys and unbox it.
4. Those throw TypeError and RangeError, whose adapters use the same helpers.

An array index starts the same chain: its bounds check throws RangeError.

**What is taken.** The static default library has the adapters of `Error` and of its classes derived from it. An
executable declares those and links them. Only classes that the default library declares are taken, never by name alone: a
program's own `NS.TypeError` or subclass of `Error` still gets an adapter of its own. For gc, rc and none; not with
`-mm=own`, `--atomic-rc` or `--no-default-lib`. The library's symbols are read before the program is compiled
(`readLibraryKeysAdapters`, tslang/tslang/defaultlibadapters.cpp). When the library, its marker or one adapter is missing, that
adapter is generated as before, with no message.

**The option.** `--default-lib-adapters=auto|on|off`. `auto`, the default, takes them with `--emit=exe` only; the JIT and
object files generate theirs. `on` takes them for the other outputs too, and the build has to link the static default
library. That is for measuring: `on` for object files is not a supported use yet. It is an error with `--emit=jit` and
`--emit=dll`. `off` generates them.

**The contract version.** The library says what its adapters are by a symbol, `__tskeys_contract_<version>`; a compiler takes
them only from a library with its own version. Raise `ANY_KEYS_CONTRACT_VERSION` (Defines.h) when any of these changes: an
adapter's signature, an `ANY_KEYS_OP_*` number, the layout of a box, who owns an adapter's result, a type descriptor's
record (`TYPE_DESCR_*`), the vtable's slot of the member table (`CLASS_VTABLE_MEMBERS_SLOT`), or that table's header
(`MEMBERS_HEADER_*`). A library built before is then not used for this until it is built again.

**Measured** (Windows x64, Release compiler, `-mm=gc --opt --opt_level=3`, the best of 5, `off` and `auto` by turns on an
idle machine; the programs are in `tslang/test/tester/error-adapters`). "Before the link" is the total of `--mlir-timing`
with `--emit=obj`, "whole" the wall time of `--emit=exe`. IR lines are of `--emit=llvm --opt_level=0`. For `auto`, the IR lines
and the time before the link were taken with `on`, as `auto` generates with those outputs.

| Program | | IR lines | Before the link | Whole | Executable |
| --- | --- | --- | --- | --- | --- |
| throw.ts | `off` | 25,037 | 0.912 s | 1.082 s | 485,888 |
| | `auto` | 2,611 | 0.242 s | 0.398 s | 489,472 (+0.7%) |
| indexer.ts | `off` | 22,672 | 0.874 s | 1.017 s | 481,792 |
| | `auto` | 3,199 | 0.264 s | 0.413 s | 485,376 (+0.7%) |
| map.ts | `off` | 29,203 | 1.143 s | 1.313 s | 501,248 |
| | `auto` | 7,009 | 0.478 s | 0.621 s | 505,856 (+0.9%) |
| every_error.ts | `off` | 54,616 | 2.159 s | 2.270 s | 583,168 |
| | `auto` | 27,047 | 1.397 s | 1.550 s | 591,360 (+1.4%) |

rc and none gain too: throw.ts whole 1.349 -> 0.406 s under rc, 1.053 -> 0.384 s under none. A program of three
modules, one of them generated twice as another reads its subclass of `Error` by key (elsewhere_main.ts): 3.50 -> 2.91 s
under gc, 4.44 -> 3.82 s under rc.

**The cost is size.** The library's adapters are linked with all they call. The four programs of the table grow by 0.34
to 1.43% on Windows and by 0.03 to 3.33% on Linux (x86-64), over gc, rc and none. The most is every_error.ts under none
on Windows (610,304 -> 619,008 bytes) and throw.ts under none on Linux (248,880 -> 257,168 bytes). rc_loop.ts and
elsewhere_main.ts are within the same ranges.

## 15. Modules of an executable compiled at the same time (2026-12-28)

`--emit=exe` compiled a program and the modules it imports one after another. It now compiles them on a pool of
`--jobs` threads (default: the hardware threads), in two stages (tslang/tslang/programbuild.cpp):

1. **Generate** each module's MLIR, each with its own context, source manager and copy of the options.
2. **Finish** each module into an object, the biggest source first. MLIR and its context are freed once the object is
   written. Then the link.

Between the two run the steps that look at the whole program, on one thread as before (a module one of them has to
generate again is generated on the pool). They need every module's MLIR, so no module can be finished before all are
generated.

**Why the imports are scanned.** Which files are the program's modules, and their order, is known only once the program
itself is generated. To not wait for that, the import statements are read from the files' texts at the start
(tslang/tslang/importscan.cpp) and every file named is generated at once, beside the program. What the scan missed is
started when the program is done. A file the scan found that is no module of the program is dropped, with its
messages.

Messages are held for each module and printed in the order of a build on one thread. The objects are the same whatever
the job count. `--jobs=1` takes the one-thread route, as do `-mm=own`, `--obj`, stdin, an import cycle,
`--split-dwarf-output`, `TSLANG_GPU_DUMP` and the LLVM and MLIR options that print or count across modules (`--mlir-timing` among them, so
it does not time the parallel route).

**Measured** (Windows x64, 24 cores, 24 threads, Release compiler, `-mm=gc --opt --opt_level=3`). "Before" is the
compiler without this change. Each cell is the best time of the whole build / the best time up to the link (when
`--verbose` prints the linker's command line), and the peak working set of the compiler's process, without the linker.
One file: 20 runs or more; the others: 3 or more, those marked (1) fewer. `*`: other work loaded the machine by 10% or more during that run.

| | 1 file | 19 modules | 77 modules |
| --- | --- | --- | --- |
| before | 0.254 / 0.195 s, 68 MB | 24.4 / 24.3 s, 0.92 GB | 133.9 s, 4.6 GB (1) |
| `--jobs=1` | 0.253 / 0.195 s, 68 MB | 25.1 / 24.9 s, 0.93 GB | 128.7 s, 4.6 GB (1) |
| `--jobs=4` | 0.253 / 0.196 s, 64 MB | 9.5 / 9.4 s, 0.82 GB | 25.2 / 24.9 s, 2.2 GB |
| `--jobs=8` | 0.256 / 0.198 s, 65 MB | 9.0 / 8.8 s *, 1.0 GB | 18.3 / 17.9 s *, 2.8 GB |
| `--jobs=16` | 0.254 / 0.197 s, 64 MB | 8.5 / 8.3 s, 1.2 GB | 17.4 / 17.0 s, 3.5 GB |
| default (24) | 0.254 / 0.196 s, 64 MB | 8.4 / 8.2 s *, 1.2 GB | 16.6 / 16.2 s *, 4.0 GB |

(1) Measured the day before on the same machine, whole build only.

**The limit is one module.** In the 19 modules one is far larger than the others. At 16 jobs the other 18 objects are
written 3.9 s after the start and that one 8.7 s after it. Its finishing alone is about 6 s of the one-job build, on one
thread, mostly LLVM's optimizer and code emission. More jobs do not change that; only making one module faster, or
splitting it, would.
