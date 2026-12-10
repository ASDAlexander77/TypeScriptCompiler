# Whole-program ownership facts for `--emit=exe`: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Decided by the user, 2026-12-10:** in a program's entry module an exported function, and a method or constructor of an exported class, is closed: no other module calls it, so it needs no `@keeps` or `@lends` there. The same file built as a library (`--emit=obj`, `--emit=dll`) keeps today's errors.

**Goal:** A program built by one `tslang --emit=exe -mm=own main.ts` command, whose imported `.ts` modules the compiler builds itself, gets the ownership facts of all its modules without `--own-facts`, and without `@final` on a class that no module of the program extends.

**Architecture:** Two things are missing today, and they point in opposite directions. Downward: the program's module is compiled before its imports (`tslang.cpp`, `main`: the program's object is written, then `compileImportedModules` runs), so it has no facts for calls into them unless `--own-facts` names objects built by hand. Upward: a module with an exported class cannot know whether a module that imports it extends the class, so every method of that class "may be overridden in another module" (TSLANG_ISSUES item 48, "Still open"). The driver of a program build sees every module, so it can supply both: it compiles the imports first and hands their facts on, and it collects from every module the classes extended from outside their own module and hands that list to each compile, which then treats every other exported class as closed.

**Tech Stack:** C++ (the driver `tslang/tslang/tslang.cpp`, `borrowfacts.cpp`; the pass `OwnershipSignaturePass`), ctest with multi-file tests.

**Spec:** [docs/own-memory-model.md](../../own-memory-model.md), "Separate compilation" and "`@final`"; `TSLANG_ISSUES.md`, item 48, "Still open from 48"; own design log section 31 (`tslang/docs/superpowers/specs/2026-09-24-own-memory-model-design.md`): a program's exports are seen by no other module.

## Global Constraints

- Only a build where the driver compiles the imports itself is changed: `--emit=exe` and `--emit=dll` reaching `compileImportedModules`. `--emit=obj` of one module, and a module given as `--obj=`, stay as they are: their world is open.
- The upward facts (Tasks 3 and 4) are for `--emit=exe` only. A DLL's exported classes can be extended by whatever loads it, so a DLL is never a closed world; `transform.cpp` closes exports only for `isExecutable || isJit`, and this plan keeps that line. The downward hand-on of import facts (Task 2) is for both.
- The tests of Tasks 2 and 4 read `--own-report` (plan `2026-12-10-own-report.md`): that plan is built first.
- A module given as an object (`--obj=`) may hold a subclass the driver never sees. If the program is linked with any object or library the driver did not compile from source in this run - other than the default library - the upward facts are off for the whole build.
- A fact that is wrong here is a double free: a class taken for closed that is extended. When in doubt the class is open.
- The same source must print the same output as under gc. Every test in this plan runs the program and compares.
- No change to what `--own-facts` does.
- The JIT and the JIT cache are out of scope (they compile imports through `jitcache.cpp`, with facts since #1146); the last section says what is left for them.

## Review Focus

- Modules that import each other in a cycle: `CompileOptions` has a flag for an import that led back to a file still being generated. With a cycle, both directions are off and the build is what it is today.
- A class extended by a class expression or a mixin in another module (`class X extends mix(Base)`): the collection must see the base through the call, or mark `Base` open.
- A class used as a type argument or cast from `any` in another module, then extended there through an alias (`const B = Base; class X extends B`).
- A declared class (`declare class`) with the same name as a module's class: a declaration is never closed.
- An exported class of the program's own entry module: section 31 already says nothing sees it, yet `callableFromOutside` still treats its methods and constructor as callable from outside (measured: the guide's `m1_keeps_err` example is refused under the JIT). The user chose closed (Task 1).

---

### Task 1: A program's own exports are closed

`OwnershipSignaturePass` takes `executable` (true for `--emit=exe` and the JIT's entry module) and uses it in `OwnershipSignatureInterfaces.cpp` and `OwnershipSignaturePass.cpp` to close interfaces and exported records. `callableFromOutside` (`OwnershipSignatureClosedWorld.cpp:11`) does not read it: an `export`ed function or a method of an exported class of the entry module is open. Measured on `e8210c74`: an exported `Holder` whose constructor stores its parameter is refused under `--emit=jit` with "it can be called from another module; '@lends' or '@keeps' would say it in its signature". The guide shows this error and says its examples run under the JIT, so it was put to the user, who chose closed.

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipSignatureClosedWorld.cpp` (`callableFromOutside`)
- Modify: `docs/own-memory-model.md` ("`@keeps`", "`@lends`", "`@record`", "`@immortalizes`": each "Without it" error is a library's)
- Test: `tslang/test/tester/own/own_program_export_kept.ts`; `tslang/test/tester/CMakeLists.txt`

- [x] **Step 1: Ask the user.** Answered 2026-12-10: closed.
- [ ] **Step 2: Write the failing tests.** `own_program_export_kept.ts` is the guide's `m1_keeps_err` source with `function main() { const h = new Holder(new Tag("a")); print(h.tag.name); }`. `test-jit-own-program-export-kept`: `test-runner -jit -mm=own` on it, output `a`. `test-own-library-export-kept`: `tslang --emit=llvm --no-default-lib -mm=own -o -` on the same file, `PASS_REGULAR_EXPRESSION "is a parameter, kept here, but -mm=own cannot make the callers of"` (a library: still the error).
- [ ] **Step 3: Run.** Expected: the JIT test fails with the error; the library test passes.
- [ ] **Step 4: `callableFromOutside` returns false first when `executable` is set and the function has a body.** A declaration stays callable from outside: its body is another module's. Check the other readers of "exported" in the pass that do not ask `executable` yet (`grep -n '"export"' tslang/lib/TypeScript/OwnershipSignature*.cpp`): `OwnershipSignaturePass.cpp:978` and `OwnershipSignatureInterfaces.cpp:817`, `:1170` already do. Three do not and are to be examined, each with a test of its own before it is changed: `OwnershipSignatureGlobals.cpp:217` (an exported global), `OwnershipSignatureInterfaces.cpp:1184` and `OwnershipSignatureKeepers.cpp:73` (an exported array is not a keeper). A global is different from a function: an imported module cannot call the program's function, but the question for each is whether anything outside the entry module can reach it, and the answer in a program is no.
- [ ] **Step 5: Run both tests, then `ctest -C Release -R "own" -j 8`.** A test that expected one of these errors from a file with a `main`, run under the JIT, now runs: move it to compile as a library (`--emit=llvm`, no `main` needed) so the error stays pinned, and list it in the commit message.
- [ ] **Step 6: Loop the new program 3000 times and compare peak memory with rc's**, as for any newly accepted program.
- [ ] **Step 7: Update the guide.** Each decorator's "Without it" example says the error is what a library gets (`--emit=obj`); in a program the compiler sees every caller. The line at the top, "Every example below compiles (or fails, where it says so) with `tslang -mm=own --emit=jit`", gets the exception. Commit.

### Task 2: Imports are compiled before the program's passes run, and their facts are handed on

**Files:**
- Modify: `tslang/tslang/tslang.cpp` (`main`: the `BuildExe`/`BuildDll` branch near line 866; `compileImportedModules` at line 528)
- Modify: `tslang/tslang/borrowfacts.cpp` (a function that reads one object's facts into `CompileOptions`)
- Modify: `tslang/lib/TypeScript/MLIRGenModule.cpp`, `tslang/include/TypeScript/MLIRGen.h` (make what `addImportedOwnObjectFacts` does callable on a finished module)
- Test: `tslang/test/tester/own/own_program_facts_main.ts`, `own_program_facts_lib.ts`; `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Produces: `void addOwnFactsOfObject(CompileOptions &compileOptions, const std::string &objectFile);` in `borrowfacts.cpp` - appends the object's `SHARED_LIB_OWN_OBJECT_FACTS` texts to `compileOptions.importedOwnFacts` and the file to `importedOwnFactsFiles`, as the loop at the end of `readOwnFacts` does (which then calls it).
- Produces: `void mlir::typescript::addImportedOwnFactsToModule(mlir::ModuleOp module, llvm::StringRef factsText, CompileOptions &compileOptions);` - what `MLIRGenImpl::addImportedOwnObjectFacts` does (`MLIRGenModule.cpp:1975`), for a module that is already generated. The implementer reads that function first: if it needs state of `MLIRGenImpl` that is gone after generation, the alternative is to find the imports before generation (the JIT cache does: `jitcache.cpp`, `manifest.imports`) and say which was done in the commit message.

Why a new order: `sourceImports` is filled while the program's module is generated, and `importedOwnFacts` is read at the end of that generation. So the facts of an import cannot be there in time unless they are attached afterwards.

- [ ] **Step 1: Write the failing test.** `own_program_facts_lib.ts`:

```typescript
export class Inner { constructor(public x: number) {} }
@final
export class Outer {
    inner: Inner = new Inner(3);
    w: number = 2;
}
export function width(o: Outer): number { return o.w; }
```

`own_program_facts_main.ts`:

```typescript
import { Outer, width } from "./own_program_facts_lib";

function main() {
    const o = new Outer();
    const i = o.inner;      // a borrow of o.inner
    const w = width(o);     // frees nothing: the borrow stays a borrow
    print(i.x + w);
}
```

Two ctests. `test-own-program-facts-ir`: `tslang --emit=mlir-affine --no-default-lib -mm=own -o -` on the main file has `__own_counted` today (the call may free anything, so `i` is counted) - this one documents the single-module view and must keep passing. `test-own-program-facts-exe`: `tslang --emit=exe --no-default-lib -mm=own --own-report own_program_facts_main.ts -o <work>/p.exe`, then run `p.exe`: output `5`, and `FAIL_REGULAR_EXPRESSION "own-report: counted"`.

- [ ] **Step 2: Run.** Expected: `test-own-program-facts-exe` fails: the program is built with `i` counted.
- [ ] **Step 3: Reorder the build.** After the program's module is generated and before `runMLIRPasses` on it: when the action is `BuildExe` or `BuildDll` and the model is own, compile the imports (`compileImportedModules`), and inside its loop, after each import's object is written, call `addOwnFactsOfObject` on the options the later imports and the program are compiled with. `imports` is already in dependency order ("each after those it imports"). Then attach the collected facts to the program's module and run its passes.
- [ ] **Step 4: Run both tests and `ctest -C Release -R "own_facts|own-facts|import" -j 8`.** Expected: pass.
- [ ] **Step 5: Commit.**

### Task 3: The classes extended from outside their module

**Files:**
- Modify: `tslang/include/TypeScript/DataStructs.h` (`CompileOptions`)
- Modify: `tslang/tslang/tslang.cpp` (`compileImportedModules`: two loops in place of one)
- Create: `tslang/lib/TypeScript/ProgramClassFacts.cpp`, `tslang/include/TypeScript/ProgramClassFacts.h`; add to `tslang/lib/TypeScript/CMakeLists.txt`
- Test: `tslang/unittests/MLIRGen/` is for MLIRGen helpers; this is tested end to end in Task 4

**Interfaces:**
- Produces in `CompileOptions`: `bool programClosed = false;` (the driver compiled every module of the program from source in this run) and `std::vector<std::string> classesExtendedOutside;` (full names of classes some module extends that it does not define).
- Produces: `void mlir::typescript::collectClassesExtendedOutside(mlir::ModuleOp module, llvm::StringSet<> &extendedOutside);` - for each class storage type the module defines a vtable for, if the first field of its storage is a class storage whose vtable this module does not define, add that base's name; and add every base named by a construct it cannot follow (a class value that is not a plain reference to the class).

- [ ] **Step 1: Split `compileImportedModules`.** First loop: generate each import's MLIR and keep the module, its context and its options. Then `collectClassesExtendedOutside` over every kept module and the program's module. Second loop: for each kept module set `programClosed` and `classesExtendedOutside`, run its passes, write its object (with Task 2's hand-on of facts between them). The program's module gets the same two fields before its passes.
- [ ] **Step 2: Set `programClosed` false** when any `--obj=`, `--lib=` or shared library other than the default library is linked, when an import cycle was found, and for every action other than `BuildExe` (a DLL included).
- [ ] **Step 3: Build; run `ctest -C Release -R "import|own" -j 8`.** Expected: nothing changes yet: no pass reads the fields.
- [ ] **Step 4: Commit.**

### Task 4: The signature pass closes what the program closes

**Files:**
- Modify: `tslang/lib/TypeScript/OwnershipSignaturePass.h` (two constructor arguments and members: `bool programClosed`, `llvm::StringSet<> extendedOutside`)
- Modify: `tslang/include/TypeScript/Passes.h`, `tslang/tslang/transform.cpp` (`createOwnershipSignaturePass`, line 197)
- Modify: `tslang/lib/TypeScript/OwnershipSignatureClosedWorld.cpp` (`callableFromOutside`: the walk up the bases; `findOpen`: the call of `openFamily(index, symbol, "an override may be defined in another module")`)
- Modify: `tslang/lib/TypeScript/OwnershipInferenceDiagnostics.cpp` (the note "may be overridden in another module", lines 1058 and 1073: unchanged text, no longer reached for a closed class)
- Test: `tslang/test/tester/own/own_program_closed_main.ts`, `own_program_closed_lib.ts`, `own_program_extended_main.ts`, `own_program_extended_lib.ts`; `tslang/test/tester/CMakeLists.txt`

**Interfaces:**
- Consumes: `CompileOptions::programClosed`, `classesExtendedOutside` (Task 3).
- The rule: with `programClosed`, an override "defined in another module" is possible only for a class whose name is in `extendedOutside`, or one of whose bases is. For every other class of this module, a virtual family is the members this module defines.

- [ ] **Step 1: Write the failing tests.** `own_program_closed_lib.ts` is the lib of Task 2 without `@final` on `Outer`, plus a method `area() { return this.w * 2; }` and `describe() { const i = this.inner; const a = this.area(); return i.x + a; }`; its main prints `new Outer().describe()`: expected output `7`, and no `own-report: counted` in the build. `own_program_extended_*`: the same lib, and a main that defines `class Wide extends Outer { area() { this.inner = new Inner(9); return 1; } }` and prints `new Wide().describe()`: expected output what gc prints (`4`), and `own-report: counted` present - the class is extended, so the count must stay.
- [ ] **Step 2: Run.** Expected: the closed test fails (counted today); the extended test passes today and must keep passing.
- [ ] **Step 3: Implement the rule** in the two places named. Nothing else in the pass changes.
- [ ] **Step 4: Run both tests under own, and the extended program 3000 times in a loop against a guard-page heap or under `--sanitize=address` on Linux.** A wrong closure shows as a read of freed memory in `describe`.
- [ ] **Step 5: Add the Review Focus tests:** a mixin (`class X extends mix(Outer)`), an alias (`const B = Outer; class X extends B`), an import cycle, and a build with one module given as `--obj=`: in each, `Outer` must be open (the count stays).
- [ ] **Step 6: Run the full ctest suite and `mm_fuzz.py --deep` (it generates subclasses that free fields) over 300 seeds.** Commit.

### Task 5: The guide

**Files:**
- Modify: `docs/own-memory-model.md` ("`@final`", "Separate compilation"), `docs/own-rules.md` ("Facts about functions"), `TSLANG_ISSUES.md` (item 48: closed), `docs/own-readiness.md` ("What is left", item 4)

- [ ] **Step 1: Say when `@final` is still needed:** a library, a module given as an object, and a class that is extended but whose one method is not overridden.
- [ ] **Step 2: Commit.**

## Left for the JIT

The JIT cache compiles a program's modules one by one and keeps their objects between runs (`jitcache.cpp`). The upward facts make a module's object depend on every module that imports it: a new subclass in `main.ts` must rebuild the base's module. The cache's manifest would need `classesExtendedOutside` in each entry's key. Not planned here.

---

## Verification of this plan (2026-12-10)

Checked against `e8210c74`: the order in `main` (`tslang.cpp`: `runMLIRPasses` at about line 838, the program's object, then `compileImportedModules` at 881); `compileImportedModules` (`:528`) and its dependency order; `readOwnFacts` (`borrowfacts.cpp:228`) and `importedOwnFacts`, read in `MLIRGenModule.cpp:1964`; `addImportedOwnObjectFacts` (`:1975`); `callableFromOutside`, `findOpen`, `openFamily`; the constructor of `OwnershipSignaturePass` and `executable`; the guide's `@final` and `@keeps` examples run on this commit (the `@final` example no longer gives an error: the string is copied, and an object in its place is counted; the guide is corrected in the same change as this plan). Not checked: that `addImportedOwnObjectFacts` can run on a finished module; how a class's base appears in a module that extends a class through a mixin; that the lib and main of Task 2 show `__own_counted` exactly as described (the single-module form of the same shape does: an exported class without `@final`, `const i = this.inner; const a = this.area(); return i.x + a` - one counted retain; none with `@final`).
