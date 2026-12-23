# `-mm=own` with a counted fallback: keep rc's count where single ownership cannot be proven

Date: 2026-11-22. Status: draft for approval.

## Intent and why

`-mm=own` infers one owner per heap block (move, else borrow, else compile error) and counts nothing
at run time. Single ownership works, but extending inference is slow work: inside function bodies
every code shape needs its own rule, and what is still refused is a long tail (about 186 corpus
files, and a 55-file source change before `native_ts_graphics` compiled). The evaluation of
2026-11-22 kept rc and own on the same IR ([[rc-own-sharing-is-structural]]). It found that the
biggest lever left is to fall back to rc's count for the one object inference cannot place, in
place of an error.

Own is already rc's IR with the retains erased that inference proves belong to the one owner
(`tslang/tslang/transform.cpp`: the verifier, then `OwnershipSignaturePass`, then
`OwnershipInferencePass`). Where inference cannot erase a retain, it reports today. With this
design it can instead **leave that retain in place**, and the object is counted from then on.

What this changes in own's promise: "no counting at run time" becomes "no counting except where the
compiler says it kept a count". The fallback is opt-in per program and every place it is used is a
warning, so a program that does not use it compiles as before.

## Decisions taken

- **Releases honor a count always under own** (user, 2026-11-22). Every release under own checks the
  block's header word for extra owners, whether or not the program uses the fallback. There is one
  ABI under own and one default-library build. A program, a library and the default library can be
  mixed freely, whatever each was compiled with.
- Not re-opened: rc and own stay on shared IR; `ReadonlyArray` and `as const` are not ownership facts.

## Goals

- A program compiled with `-mm=own --own-fallback=count` compiles where own's inference reports one
  of the tier 1 errors below. The object involved is counted, the program runs correctly, and a
  warning says where.
- Without the flag, own reports exactly what it reports today: same errors, same accepted programs,
  and the same erased retains (the IR before lowering is unchanged, but for the two places sections
  4 and 6 name: a field taken out of a call's result, and an `@atomic` class).
- Own's release keeps its cost: a block with one owner is freed by a release that tests a single
  word against zero.
- Measurable gain: the corpus files accepted under own with the flag rise from the current figure
  (re-measured as step 1 of the plan), and `native_ts_graphics` builds from its source *before* the
  55-file own port.

## Non-goals

- Making the fallback the default. Own without the flag stays the strict model.
- The refusals that have no retain to keep: errors from MLIRGen, from `OwnershipSignaturePass`, and
  the by-design refusals that point at `Shared<T>` (`new Map<string, Node>()`, `new Array<Node>()`,
  `filter` over class instances, `reduce` without an initial value). Tier 3 below lists them; each
  needs its own design.
- Cycle collection. A cycle through counted objects leaks, as under rc.
- Changing rc. The fallback reuses rc's ops and placement; rc's lowering is not touched.

## Anti-goals (a failure even if it "works")

- Any change to the code or the decisions of a program that does not pass the flag, beyond the
  release's new test of the header word.
- A counted object freed earlier than own's analysis already assumes. The fallback may only make an
  object live **longer** than inference thinks, never shorter. This invariant is what keeps every
  fact other functions and modules rely on (frees nothing, fresh result, borrow of a field) sound
  without re-deriving it.
- A silent fallback: every counted place is a warning, and a warning can be made an error.
  *(Deviation, 2026-11-23 final review: no option makes these warnings errors; the user docs say to
  leave the flag out for that. `--nowarn` hides them, and a JIT run served by the JIT cache prints
  none, as for every warning.)*
- Measurable slowdown of the ray tracer under own without the flag.

## Constraints found in the code

1. **Counting belongs to the block, and its releases are everywhere.** Under own a release frees
   unless the block is immortal (`OwnershipRoutineLogic::emitIfLastReference` → `emitIsMortal`), and
   a type has no retain routine (`TypeOfOpLowering` leaves it empty except for `Shared<T>` handles).
   A kept retain is only safe if every release of that block - in other functions, other modules,
   type release routines and the default library - decrements instead of freeing. That is why the
   release check is always on.
2. **The header word is in use under own.** It holds 0 (one owner), `HEAP_BLOCK_IMMORTAL` (all bits),
   or the WeakRef weak count in the low bits with the dead bit at `bits - 2`
   (`Defines.h`, own spec 84). The top bit is the shared bit of a counted block. A count of extra
   owners needs bits of its own.
3. **rc counts every owner; own's first owner holds an implicit share.** rc's `__tslang_dec_ref`
   frees when the count goes from 1 to 0. Own always erases the retain of a block's first owner
   (that is what inference proves), so the retains a dry run leaves are second owners. The word
   under own therefore counts **extra** owners: 0 is "one owner", which is what every block holds
   today.
4. **The precedent exists.** `OwnershipInferencePass::runOnFunction` runs a dry run; where it fails,
   `makeStringCopies` repairs the function (a string copy for each retain the dry run could not
   erase, and for each field read lent to a call that may free it), then the real run decides. For a
   `Shared<T>` handle the same repair already **keeps a retain** (and a release after the call)
   instead of copying. The fallback widens that branch from handles to every heap object.
5. **Not every refusal has a retain to keep.** Probed on 2026-11-22 with `--own-skip-inference`
   against `-mm=rc`, both at `--emit=mlir-affine`:
   - `h.node = n; g.node = n` (a second owner) and `let t = a[i]; a[i] = a[j]; a[j] = t` (a swap
     through a local): own's IR before inference has exactly rc's retains and releases.
   - `const first = h.node; h.node = new Node(1); print(first.value)` (a borrow used after its owner
     let go): under own MLIRGen makes no local and no retain (`__owned_result_named` load), where rc
     makes a local with `ts.RetainSlot`. There is nothing to keep. The same shape is refused for a
     string too (`const first = h.name; h.name = "b" + 2; print(first)`), while a `Shared<T>` field
     in that shape compiles.
6. **Ops written for a block that dies at its release.** `TakeOutOfFieldOpLowering` empties a field of
   an object about to be released, assuming the release frees it. `StackPromotionPass` marks a
   promoted block immortal and erases its retains and releases, assuming it dies with the frame.
   `RetainCellOpLowering` is an error under own. The share routine (threads) is empty except under
   rc.

## Approaches considered

| | How a release knows the block is counted | Trade-off |
| --- | --- | --- |
| **A. Count in the header, checked by every own release (chosen)** | Run time: the word is 0 for one owner, more for extra owners | One ABI; any mix of modules is safe; per object, not per type. Costs a changed release shape everywhere (expected to be neutral, to be measured). |
| B. The same, only in programs built with the flag | Run time, but only in flagged builds | Unflagged builds byte-identical. Needs a second default-library build per target, and a module built without the flag that releases a counted object frees it while it is shared. |
| C. Counted types, decided at compile time (as `Shared<T>` is) | Static: every release of a counted class decrements | No run-time test for other types. A type counted in one module is not counted in another that releases it inline, so it needs the fact exported, and it is coarse: one fallback counts every object of the class. |

The user chose A.

## Design

### 1. The header word under own

(Since 2026-12-23 the word is 32 bits on every target: the second column below is the only one.)

Under own the word becomes three fields plus the existing markers. Exact widths are the builder's
call; the proposal is:

| Bits (64-bit word) | Bits (32-bit word) | Meaning |
| --- | --- | --- |
| all set | all set | `HEAP_BLOCK_IMMORTAL`, tested first (unchanged) |
| 63 | 31 | shared bit (unchanged; set only by the share routine, see 6) |
| 62 | 30 | dead bit: a tombstone kept for WeakRefs (unchanged) |
| 31-61 | 15-29 | **extra owners**: owners beyond the first, kept by the fallback |
| 0-30 | 0-14 | weak count (narrowed from 0-61 / 0-29) |

An increment that would overflow either count makes the block immortal instead (a leak, never a
double free). The builder checks the 32-bit limits (32767 extra owners or WeakRefs) against the
default library's tests. *(My call: equal halves. Narrower weak counts are acceptable because WeakRef
use is rare.)*

### 2. The release under own

`emitIfLastReference` under own (for a block that is not a `Shared<T>` handle) becomes:

```
word = load header
if word == 0:                    # one owner, no WeakRef: the common case
    destroy (release fields) and free
else if word == IMMORTAL:        # literal, keeper, stack block
    nothing
else if extra(word) > 0:         # counted: one owner fewer
    store word - (1 << extraShift)
else:                            # last owner, WeakRefs remain
    destroy and bury (emitFreeOrBury, unchanged)
```

Today's path tests `word != IMMORTAL`, destroys, and then `emitFreeOrBury` loads the word again for
the weak count. The new fast path tests `word == 0` once and frees without the second test. The ray
tracer timing under own, before and after, is the check that this is neutral or better. All
releases under own take this shape, with or without the flag, including type release routines, the
array and `any` routines in the runtime that release elements, and the default library's own
build. The plan lists them by grepping for `emitIsMortal` and the runtime's free paths.

The retain under own, emitted only for a retain the fallback kept (marked, see 3), adds
`1 << extraShift` unless the block is immortal. `RetainOpLowering` and `RetainSlotOpLowering` keep
their error ("ownership inference left a retain behind") for an unmarked retain.

### 3. Where inference keeps a retain (tier 1)

Inside `OwnershipInferencePass::runOnFunction`, in the step that repairs a function after a failed
dry run, with `--own-fallback=count`:

- **A retain the dry run could not erase** (the set `makeStringCopies` walks: not erased, not a
  capture retain, not a field-borrow retain) of a value that is not a string:
  kept, marked `__own_counted`. The releases rc placed for the same value are kept too, and the
  real run must neither erase nor move them. A string keeps its copy as today.
- **A field read lent to a call that may free it** (`callCopies`) of a value that is not a string:
  a retain before the call and a release after it, unless the callee keeps the argument. This is
  the existing handle branch, widened.

A function that passes the dry run is decided exactly as now.

**The unit is a refused value, with all of its rc ops.** *(My call, from the builder check.)* What is
counted is the value whose check failed, and it keeps every retain and release rc placed for it,
not only the retains the dry run left over. Its birth reference has no retain (rc hands the first
taker the value's own reference, `OwnershipInferenceMoves.cpp`), so keeping the rest leaves a word
that counts extra owners. Keeping only a later retain is not enough. In `h.node = n; h.node = other;
g.node = n`, the move's retain and the source's releases are what keep `n` alive until `g.node`
retains it.

- `checkValueMoves` already commits a value's move erasures only when its check passes, so a refused
  fresh value keeps all its ops. That is the model.
- Some report sites commit erasures for a value they report: the array-view report puts the
  reported retains into `fieldBorrowRetains`, which `decideRetains` erases and `makeStringCopies`
  skips (`OwnershipInferenceClosures.cpp`). The builder audits every tier 1 report site, including
  every site that records into `fieldBorrowRetains` or `captureRetains`. A site that cannot leave its
  value's rc ops whole stays an error and is out of tier 1. The prototype's measured figure replaces
  "63 for sure".
- A refusal with no rc op to keep, such as a value rc hands to two consuming declarations with no
  retain (the comment in `OwnershipInferencePass::decideRetains`), stays an error.
- *(Added 2026-11-23, Task 7, after the fuzzer.)* A report a repair resolves is never counted: a
  `let` the repair reshapes - its fresh values into a holder (`splitBorrowingLets`, TSLANG 66), or each
  value it is given a borrow (`classifyLocalBorrowingLets`) - is decided as without the flag. Counted
  and reshaped, its rc ops were not whole and the place it borrowed from was freed under it. The two
  repairs also leave a counted `let` alone, in case the guess made after the dry run misses.
- A value put into a field of a record held by value (a tuple local or box, `{ v: n, items: [n] }`) is
  not counted when rc gives the store no retain of its own (the literal's fields): rc takes that
  field's count with a retain of the whole record, which own erases while the record's release still
  goes through the field. An assignment to the field afterwards (`a.item = x`) has its own retain and
  is counted as any field store.
- A value whose store into a place (rc's retain, release of the old value, store) has that release
  erased by the dry run for another value (`p.v = p.v; p.v = p.v`: the first read's retain goes with
  the second store's release) is not counted: kept, its retain would stand while the release stays
  erased, and the first store's release - which the erased retain held up - frees what the field
  still holds.
- A counted local's group holds each local declared from or given a read of it (`const n16 = n15`):
  rc retains for that local and releases it, and own could erase the one as a move out of the counted
  local and keep the other.
- A value given to a call that keeps it, for which the repair makes a copy (`callCopies`: a string,
  `any`), gets its copy as without the flag, never a count.
- A captured local declared from a counted local's read (`const n8 = p2` with `() => n8...` in a loop)
  is in its group and cannot be counted, so the group is not: own's error stays. (Counted, the real
  run's error about the captured local was taken for the counted value's note, and its retain reached
  the lowering.) The lowering's "ownership inference left a retain behind" stays the check that no
  unmarked retain is left.

**The word is rc's count minus one.** Own's word counts owners beyond the first, so for each counted
value the kept rc ops must leave the word at rc's count minus one. *(Corrected 2026-11-23 from Task 2,
reviewed: the first text said a `new` is born at rc count 0 and its first owner's retain stays erased.
That is wrong.)* Under rc a `ts.New` with `__owned_result` stores 1 into the header
(`LowerToLLVM.cpp`, the `New` lowering), so a `new`, like a call's result, arrives holding its own
count and keeps **all** of its rc retains. A kept parameter keeps all its retains and gets a release
at the function's exits for the share the caller moved in. A local declared from a literal, which
rc creates at count 0, is not counted and stays an error. Keeping one too many leaks the block
silently, so the tests check the exact number of retains **and** releases kept (`own-fallback.cmake`),
and Task 3's tests watch for leaks, not only output.

**How the real run knows.** *(My call.)* The dry run records each failing value with the diagnostic
it would have reported: the error and its notes. `reporting()` today only counts failures. The
repair marks those values counted (`__own_counted` on their retains, and the value in a set the real
run reads). The real run then exempts a counted value from its own checks (moves, uses after a move,
borrow stores) and leaves all its rc ops in place. Every other value is checked as today. An error
the real run raises on a value that was not counted is still an error, so in a function with
several errors, one kept count suppresses only its own value's. The warning carries the recorded
diagnostic as its notes.

**Values own copies today stay copied.** *(My call.)* `isCopyableValue` covers strings and `any`,
and `isCopyableValueAt` covers arrays in `@copies` functions. The repair keeps copying those as
today, so nothing an accepted program can observe changes. The fallback counts only where the repair
would otherwise leave an error. That includes a string whose retain `copyForRetain` refuses (a
different block, several uses, a borrow of a known parameter): today an error, with the flag
counted.

Why this is sound (to be stated in the code as the invariant the builder protects): rc's IR is
balanced, and every erasure own makes is a balanced one (a second owner's retain with the releases
it pairs with, or a move that erases the source's releases). Keeping a value's retains and releases
as rc placed them leaves that value's ops balanced, with the first owner's share implicit (word 0).
Every kept retain makes the block live longer than own's analysis assumes, never shorter, so every
fact derived elsewhere stays true.

### 4. Ops that assume a block dies at its release

- **`TakeOutOfField`**: lowering empties the field only when the object has no extra owners (it will
  be destroyed: word 0, or WeakRefs only). When the object has extra owners, its field stays and what
  it holds gains one owner (it is now held by the field and by the place it was handed to), through
  the field type's counted retain. The immortal case is unchanged. *(Amended 2026-11-23, Task 4 review.)*
  A field taken out of a call's own result is a `TakeOutOfField` too, **in every own build, with or
  without the flag**, as every own release honors extra owners: a callee built with the flag (another
  module) can return a counted object to a caller built without it. This is one of the two places the
  IR before lowering changes without the flag (the other is the `@atomic` class of section 6); its
  cost is a header load and two branches per such take.
  A field whose value is reached only through a type descriptor (a tagged union's payload, a closure)
  cannot be given an owner under own: such a value is never counted, and with the flag neither is an
  object that may have such a field (`mayHoldDescriptorField`), so nothing refuses the take: the field
  is emptied, as without the flag. *(Amended 2026-11-23, final review: rounds 1-2 refused the take;
  round 3 replaced that with the rule on the object.)*
  Known limit: that rule sees this module's classes only. An object of another module's class with
  such a field, seen here as a base class, an interface, `any`, `unknown` or `Opaque`, can be
  counted; its field taken out of a call's result is then emptied under its other owners (they read
  it as empty later, never freed memory). Exporting the fact with the module's facts is a follow-up.
- **Stack promotion**: a value with a marked retain, or reachable from one, is not promoted. A kept
  retain is an escape.
- **Keepers / `MakeImmortal`**: unchanged. Marking a counted block immortal discards its counts,
  which is safe because nothing frees an immortal block.
- **WeakRef / `@weak`**: unchanged in behavior. A tombstone appears only when the last owner, counted
  or not, lets go.
- **Cells** (`RetainCellOp`): not in tier 1. The closure refusals stay errors (tier 2 candidate).

### 5. Diagnostics

Each kept retain is a warning at the location of the error own would have reported, with that
error's text as a note, so the reason is the one users already know:

```
w.ts:8:5: warning: -mm=own counts this object here (--own-fallback=count); a cycle through it is never freed
w.ts:8:5: note: 'n' is used here after its value was moved
w.ts:7:5: note: value moved here
```

One warning per kept retain; no summary line. `--own-fallback=error` (the default) keeps today's
errors. *(My call: the flag takes `error|count` so a later `copy`-like mode or a `-Werror`
equivalent fits; a warning can already be made fatal with the existing warnings-as-errors option,
if there is one - the builder checks.)*

### 6. Threads

A counted object that crosses to another thread needs atomic counts, and a rule per module cannot
see it: a module with no threads can hand a counted object to another module, or to the default
library, which shares it. **Decision (user, 2026-11-22): check at share time.**

- Own's share routine (`getOrCreateShareRoutine`, empty today except under rc) is built under own
  too. It walks what is being shared, as rc's does, and sets the existing shared bit on **every
  mortal block it reaches**, as rc's does. Marking only the counted ones would not do: a one-owner
  child of a shared counted block is reachable from both threads, and either can take a count on
  it. It runs at `Thread.spawn` of a closure, a worker's message and `Shared.share`, and at a store
  into a field of an `@atomic` class and its `new` (the field barrier, as under rc). The walk stops
  at an immortal block or one already shared. *(Built, Task 5: an array's data block is not marked
  under own, since its header is its one owner and frees it without reading its word.)*
- **Only share points set the bit, as under rc.** *(Controller ruling, 2026-11-23, Task 5 review.)*
  Two threads that reach a counted object through a global, or through the mortal children of an
  immortal keeper, with no share point between them race on its count exactly as they would under
  rc: the walk stops at the immortal parent, and nothing marks what a global holds. Such programs
  are not refused. Likewise a block stored into an already shared object after its share stays
  unmarked, and a later share that reaches it may lose its bit to the other thread's plain store, as
  under rc. The `@atomic` field barrier sees only a store `obj.field = v`: a push into an array held
  by a field of an `@atomic` object is not a share point, the same as under rc.
- Without the flag this changes the IR before lowering under own (the second such place, beside the
  take of section 4): an `@atomic` class's `new` and every store into its fields emit `ts.MarkShared`,
  and its instances are no longer stack promoted.
- The release's slow path (2) tests the shared bit first. With extra owners, it does an atomic
  subtract, as in rc's `__tslang_dec_ref`. With none, the caller is the last owner and destroys the
  block (bury if WeakRefs remain). The retain kept by the fallback does the same, as `emitIncRef`
  does. The fast path `word == 0` is unchanged, since a shared block is never 0.
- The bit is set only by the thread that holds the block before any other can reach it, the rule
  rc's design already relies on.
- Cost: the walk at each share, in every own program, with or without the flag. A release of a
  block that is not shared pays nothing more; a release of a shared one takes the out-of-line slow
  path (a call, an atomic reload and a fence) where a one-owner word would free inline. On a probe
  that shares and drops 2000-node lists, the share walk and the releases together cost +27%, about
  4 ns per block (Task 5 review); that figure is not the release slow path alone. Only programs
  that share pay it. Every type descriptor under own now carries a share routine (`tsshr_`), even in
  a program that never shares: about +1.5 KB in the default library's DLL, and part of the 1-6% more
  compile time the workers tests showed (their run time is unchanged).
- A weak count on a shared block stays non-atomic, as today: a module that makes WeakRefs may still
  not share their targets (spec 84).

### 7. Tiers

| Tier | Refusals | What the fallback needs |
| --- | --- | --- |
| 1 (this design) | Inference errors where the dry run leaves a retain or a lent field read: a second owner, use after move, a borrow stored, returned or captured, an element borrow stored | Keep the retain (3) |
| 2 (next design) | A borrow used after its owner let go, where MLIRGen under own elides the local (`const first = h.node`); closures that escape and are still used (cells) | MLIRGen keeps rc's local and `RetainSlot` for the shape, so inference can erase it or keep it; counted cells |
| 3 (out of scope) | MLIRGen and signature-pass errors, including a global lent to a call that may release it (`OwnershipSignatureGlobals.cpp` reports it before inference: corrected 2026-11-23, Task 6/7); by-design refusals pointing at `Shared<T>`; missing `@keeps`/`@lends` on exported functions | Each its own design |

Tier 2 fixes the string case of the same shape as well, which is refused today.

Corpus sweep of 2026-11-22 (Release compiler on `readonly-ownership-facts` at `ab5f34ac`; each file
of `tslang/test/tester/tests` compiled `--emit=llvm --no-default-lib --opt --opt_level=3`): 1072
files, 1032 compile under gc, **863 under own, 169 refused**. By the first error of each refused file:

| Files | First message (names elided) | Tier |
| --- | --- | --- |
| 21 | `'X' is used here after its value was moved` | 1 |
| 26 | `... borrows (a field / an element / a captured variable / 'X') and cannot be stored, returned or captured` (7 wordings) | 1 |
| 7 | `... borrows the result of 'X' and cannot be stored, returned or captured` | 2: no retain in the caller (below) |
| 5 | `a value read out of the global 'X' is lent to a call that may release or overwrite it` | 3: the signature pass reports it (first listed as 1) |
| 4 | `a value takes a second reference; -mm=own cannot prove a move or a borrow here yet` | 1 |
| 28 | `... borrows 'X' but is used here after it may be released or overwritten` (4 wordings) | 1 where the borrow is a lent field read or has a retain; 2 where MLIRGen elided the local |
| 4 | `'X' borrows the result of 'X' but is used here after ...` | 2 |
| 9 | closures: `captured by a closure that escapes, and is still used`, `cannot move 'X' into it` | 2 |
| 65 | everything else: 30 messages - parameters assigned or kept, `@keeps`-shaped, object literals, `any` element access, globals' initializers, function values of another type, `Object.keys` | 3, mostly |

So on the first error tier 1 reaches **at most 51 files, and up to 79** (56 and 84 as first counted, with the 5 global-lent files) if the 28 borrow-after-release
files all have a retain. These are upper bounds. Some report sites erase what they report (3, the
audit), and a file whose first error falls back may still be refused by a later one. The plan
measures the real figure with an inference-only prototype before any change to the release.

**A borrow of a call's result has nothing to keep in the caller.** Probed with `g.node = f(h)`
where `f` returns `h.node`: under rc and under own before inference, the caller has no retain for
the result; rc's count for it is taken inside `f`, which own erases because `f` lends. Counting that
shape needs `f` itself to keep its retain, a decision across functions, so it is tier 2.

## Measuring

- **Corpus**: every file of `tslang/test/tester/tests` with `--emit=llvm --no-default-lib --opt
  --opt_level=3`, under gc, own, and own with `--own-fallback=count`. Report accepted counts, and
  the warnings per file.
- **Soundness**: `tslang/test/fuzz/mm_fuzz.py` with a mode that adds the flag, comparing output with
  gc; the `leaks` command against rc for peak growth. Run on Linux too (glibc reports double frees
  the Windows heap hides).
- **Real code**: `native_ts_graphics` at the commit before its own port, built under own with the
  flag, against its 525 tests; count the warnings.
- **Cost**: the ray tracer under own without the flag, before and after the release change (ahead of
  time, best of several runs), and the binary size of a default-library test.
- **No change without the flag**: the full own test set and the default library's own tests pass
  unchanged; the own-errors tests (`tslang/test/tester/own`, about 359 expected errors) still fail
  as expected.

## Adding a family

Added 2026-12-11. Since the user's ruling of 2026-12-09, the flag is a general rule: every refusal a count can answer
becomes a count and a warning. That work goes one family at a time, largest first, from the table in
[2026-12-10-own-fallback-refusals.md](2026-12-10-own-fallback-refusals.md). `own_err_audit.py --flag --family
"<words of the message>"` lists a family's files.

This section is how batch 1 (#1176) and the fixes after it (#1178, #1179, #1181) were done, written as rules. It also
covers what those fixes had to repair.

1. **A family is added at its report site.** The site arms the value it reports (`reporting()`, `armedSubject`). The
   repair that answers it runs between the dry run and the real run. A site that reports before inference runs
   (the signature pass) first needs a way to hand its refusal to inference as a value to count. The first such family
   builds that way, and the others use it.
2. **The repair acts only on what a second trial still refuses** (invariant I1 of `holdRefusedBorrows`). A program
   plain own accepts is never counted: the corpus sweep shows no file own accepts gaining a warning.
3. **A counted value keeps every retain and release rc placed for it, and so does its group.** Its group is each
   local declared from it or given it, and what they are given (`countedGroup`).
   - A repair that counts one value alone, such as a read held until the exit (`holdReadUntilExit`), must not leave
     a local of that value's group with rc's retain and own's releases. Two things went wrong this way, both fixed
     2026-12-11:
     - A `let` declared from a held read gave nothing it handed the value to a count: a field, an element or a
       global it was stored into, a call it was given to, a literal it was put in, a closure that captured it, a
       return, or another local that did any of these (`let v5 = G.v; G.items[0] = v5`, a double free). Such a read
       is no longer held: the `let`s declared from it may only read it (`holdReadUntilExit`).
     - A held read stored into a field of an object literal that only borrows it, the literal given to a function
       that writes its parameter's fields (`f1({ v: n11.items[0] })`, `p3.v = p2.v` counted in `f1`): the write
       released the hold's count (mm_fuzz --own-fallback --classes 1410210). Plain own keeps such a literal off a
       field write; with the write counted no caller learns of it. Such a read is not held; a function that only
       reads the field leaves it held.
     - Where the real run still leaves a retain lowering refuses, the function fails with plain own's errors
       (`leftUncountedRetain`: `let a = h.a; a = [..]`). A `let` destructured from an element (`let [a] = pair`) is
       counted with the held read since 2026-12-12: its declaration merges the element and `undefined`
       (`countable`'s `elementOrUndefined`).
     - 2026-12-12: a `let` declared from an array literal (or a constant array's copy) kept rc's retain where it is
       declared. rc makes a literal at zero and that retain is its first count; own's literal has its owner already, so
       the count was one too many and every round's array leaked (650 MB looped, 43 MB under rc). That one retain is not
       kept (`literalDeclarationRetain`). A literal given to a counted `let` later (`x = [2, 3]`) is in its group, which
       counts no literal: it stays an error.
     - 2026-12-12: a `let` reading a global that plain own cannot prove keeps its value ("'a' borrows the global 'G',
       but -mm=own cannot prove ...", `reportShapeOfSecondReference`) had no subject: the shape report disarms it, and
       nothing armed it again. It is armed with the `let` now (not one `resolvedByShare`), which keeps rc's retain of the
       read and its release.
     - 2026-12-12: a value read out of what a `let` holds (`n.items[0]`), lent to a call and the `let` given a new
       value before the call takes it, was recorded with the `let` case (`fn.reassignedArguments`), but `readCountable`
       refused the read: the store between it and the call drops what it was read out of. The real run gives it a count
       right after the read and back after the call, so a read whose last use is that call is countable - when the call
       borrows it. Given to a parameter the callee keeps, rc's retain after the read and the keeping call's count were both
       kept with no release (814 MB looped, 47 MB under rc): that one stays an error.
     - 2026-12-12: a `let` walking a list from a field (`let c = l.head; while (c) { const p = c; c = c.next;
       p.next = null }`) only borrows (TSLANG 56, borrowsOnly), not a local's value (classifyLocalBorrowingLets), so
       countWalkingLets passed over it and the trial's refusal stayed an error. A place read stored in a loop into
       such a `let` makes it a walker too; counted with its group, it matches rc's output and peak memory looped.
       Only one given nothing but reads of places and parameters: one given what a call lends back of a temporary
       (`n = g(mk(i), n)`) is a TSLANG 56 borrower too, but counted as a walk its group crashed (mm_fuzz 1871r, 2000).
     - 2026-12-12: `const nx = n.next; n.next = null; n = nx` (unlinking a list): MLIRGen folds the named `const`, so
       rc's count of it - its slot's, under rc - is not in own's IR, and the cut frees what the read holds before
       `n = nx` retains it. With the flag, a named place read whose one taker is a store into a local, rc's retain
       right before that store and no use after it, is countable; counted, that retain moves to right after the read
       (namedReadHoists, hoistCountedNamedReads, after the real run). Not under plain own's own counts, which leave a
       cut on every turn of a loop an error.
     - 2026-12-12: a borrow held in a hidden local until the function exits (holdReadUntilExit) was refused in any
       function with a `try`: the local was given back only at each `return`. It is now given back at each `return`
       and each `throw` that leaves the function (`ts.ThrowCall`). Where the exception leaves through a handler that
       only unwinds (a `finally`'s end, `ts.EndCleanup` with no successor), UnwindReleasePass gives back the frame's
       releases - the local's, and rc's release of a held call's result (its OWN_LENT_COUNT_ATTR_NAME count) - and
       the pass adds none there: a release of the local at that exit is a touch of the value's name, and that pass then
       copied none of the others (one node leaked a throw, looped). Still refused: a hold such a handler reads (under
       own a call given it there may move it, and UnwindReleasePass copies nothing past one: `finally { f(n) }`), a
       handler that leaves the function by a cleanup's end and is not that pass's (a catch that ends, a `return`), and
       a held value thrown, and a read that is itself a call in a `try` (`ts.Invoke`: no count is taken for rc's
       release of its result, and that release spent the hold's: mm_fuzz --deep 2085r, 2219r crashed).
       own_err_lent_param_result_try (fuzz 777290) and own_err_counted_read_used_in_try run with rc's output; a looped test throws
       through a rethrowing `catch`, nested `try`s, holds made inside a `try` and a `catch`, `finally`s that do not
       read the borrow and a closure's capture, flat at 10000 and 40000 rounds (49 MB; rc 61 MB).
       own_err_lent_result_freed_in_try (`finally { s += f(n) }`) stays an error. Plain own is unchanged: its holds keep refusing a function with a `try`. (Under
       plain own too, a local a `finally` passes to a call leaks on each throw through it: the same UnwindReleasePass
       guard; not changed here.)
     - 2026-12-12: a `let` given results a call lends (#1201, countedGroupWithLentResults) was refused in any function
       with a `try`. Its counts are the `let`'s own releases', given back at a `return`, before a `throw` and, where an
       exception leaves through a handler that only unwinds, by UnwindReleasePass; the same check as a hold's now
       decides (unwindHandlersGiveBack, shared with holdReadUntilExit): refused where such a handler uses a member of
       the group or where nothing gives the counts back. A lending call in the `try` (`ts.Invoke`) is given its count at
       its normal way on. own_err_fallback_lent_let_try prints rc's 30; a looped test (a `catch` that ends, a rethrow, a
       lending call that throws) matches rc's output and is flat at 10000 and 40000 rounds (47 MB, rc 47 MB); a
       `finally` reading the `let` stays an error (own_fallback_lent_let_finally_read_stays_error).
     - 2026-12-12: with #1302 (a call only lent a value is no move of it, OWN_CALL_MOVES_ATTR_NAME), a hold or a
       `let`'s group a `finally` the exception leaves through passes to a lending call (`finally { s += f(n) }`) is no
       longer refused: unwindHandlersGiveBack refuses only where such a handler touches it as UnwindReleasePass takes
       a touch (touchesCount: a retain, a release, a store, a call that keeps it). That pass then copied the hidden
       local's release to the handler's exit and took the copy for a touch of the held call's result, whose own
       release (rc's, OWN_LENT_COUNT_ATTR_NAME) it then left out: one node leaked a throw. The releases it copies in
       are skipped when it checks a later resource: each is a normal path's release of a count of its own. A looped
       test (a call's result and a place read held, a `finally` lending each, one inside a `catch`) matches rc's
       output, flat at 10000 and 40000 rounds (46 MB, rc 46 MB). own_err_lent_result_freed_in_try stays an error: its
       `f` keeps its parameter (it assigns it), so the `finally` moves the borrow.
     - 2026-12-13: a value moved into a field of an object literal being built in a local and used again after it
       (`const p = new V(1); keep({ start: p, .. }); keep({ start: p, .. })`; 34 corpus files refused for a use after a
       move, the largest group left) is counted. The move is offered to countRefusedValues as a select's is; the group's
       refusal for a value put into a record by value (rc counts that field with a retain of the whole literal, which
       own erases as the fresh values move in) is lifted for such a store (literalFieldStore), and keepCountedOps gives
       the field a counted retain of its own right before the store, as ownCountedRecords does for a borrowed field.
       The literal's release gives that one back, the value's own release its own. A looped test (two records a
       callee keeps, a record returned, an inner block's const in an outer record, one path only, a throw after)
       prints rc's output, flat at 10000 and 40000 rounds (46 MB, rc 58 MB). own_fallback_record_field_stays_error
       (the double free of fuzz 1122397) now runs as rc does, renamed own_fallback_record_field_counted. A move
       inside a `try` the exception can leave before (`moved here on some paths only`) stays an error.
     - 2026-12-13: the same for an object literal moved and used again (`const o = { n: i, items: [i] }; const h =
       { inner: o }; [o, o]; k.keep(o); print(o.n)`; newWithSpread, 00object, 00interface_object_array). Its block is
       a `ts.New` cast to the object, and the owned mark is on the cast, so countable's bornRoot took it for a block rc
       makes at zero; rc's NewOpLowering writes its count as one, as a class object's, so it is now a born root. A
       looped test (into a literal, into an array twice, through an interface, kept by a method, a `let` given a second
       literal, an inner block's record dying first, returned, a throw after) prints rc's output, flat at 10000 and
       40000 rounds (47 MB, rc 58 MB), and at 400000 rounds for the simple shapes. own_err_literal_two_records runs
       under the flag. In a function with a `try`, a `let` given a second literal after its move stays an error, as a
       class object's does.
     - 2026-12-13: a borrowing record in a function with a `try` (`let o = new C(i); const h = { inner: o }; o = new C(1);
       try { .. } catch (e) { .. }; h.inner`) is counted as rc's record, as one in a function without a `try` already
       was (countRefusedRecords refused every function with a landing pad). Its box, the local holding it, its interfaces
       and each field it borrowed must be given back by the frame's releases at a handler's exits, as a counted `let`'s
       are (unwindHandlersGiveBack, now asked through handlersGiveBackFor). A record thrown in such a function stays an
       error: it goes with the exception, and counted, each throw's record leaked (77 MB against rc's 59 MB at 1000000
       rounds). A looped test (the record before the `try`, made in it, read in it after a call that throws, a `finally`
       the exception leaves through) prints rc's output, flat at 10000, 40000, 200000 and 1000000 rounds (46 MB, rc
       58 MB), and so do a `catch` and a `finally` that read the record.
     - 2026-12-13: a string moved into a field of an object literal and used again (`let s = "s" + i; const o = { s, n: i };
       print(s)`, `{ a: s, b: s }`, a kept string parameter `{ k }` read after): plain own neither copies it there nor gives
       it a second owner, and the flag skipped it as a value plain own copies. It is offered to countRefusedValues as an
       object is (a string copyForRetain did not copy counts as an object, as countable has it). A `let` declared from a
       string made here (a concat, a number made a string) drops rc's declaration retain, as one declared from an array
       literal does (literalDeclarationRetain): rc makes the string at zero, own's has its owner. And keepCountedOps gives
       a literal's field its count where a counted LOCAL's read is stored into it, not only a counted value's (the `let`
       and the kept parameter's slot: without it the record and the local both released the string - a crash when
       looped). A looped test prints rc's output, flat at 10000, 40000 and 1000000 rounds (44.7 MB, rc 44.3 MB).
       own_err_literal_let_twice, own_err_literal_let_used_after and own_err_kept_param_record_used run under the flag.
     - 2026-12-13: a value moved into a tuple literal nested in a tuple local's literal (`let a = [x, x]; const nt = [x, [x,
       a]]; a.push(1)`) or in an object literal's field (`{ t: [x, a], n: x }`), and used again after it, is counted. rc
       counts it with the local's retain of the whole tuple (or the literal's), which own erases as the fresh values move
       in; the group's refusal for a value put into a `ts.CreateTuple` is lifted where that tuple, through any nesting,
       declares an owning local or is stored into a literal's field (literalTupleOperand), and keepCountedOps gives the
       value a counted retain right before the inner tuple is made. A looped test (an array `let` two levels down, a
       class object three, a tuple in a literal's field) prints rc's output, flat at 10000, 40000 and 1000000 rounds
       (45 MB, rc 44.5 MB); so do the tuple local returned and a tuple `let` given a new literal after.
       own_err_nested_tuple_let_used_after runs under the flag.
     - 2026-12-13: method values (design 2026-12-13-own-fallback-method-values-design.md). A class object's method value
       (`ThisSymbolRef` / `ThisVirtualSymbolRef`, a view of its object) or a method read through an interface
       (`InterfaceSymbolRef` giving the bound method, or a function-typed property's value bound to the interface's
       object) is countable (methodValueOf): a move into one is offered to the count (reportUseAfterMove), a group may
       hold one and a local holding only method values (holdsOnlyMethodValues), and an interface method value is a unit
       of its own (countable: born at zero under rc, owning nothing under own, so rc's ops, all kept, balance). A counted
       one is marked `__own_counted_bound` (keepCountedOps; plain own's move mark removed), and lowering gives it its
       object's tag (getBoundObjectTypeTag) or the interface vtable's (InterfaceSymbolRefOpLowering), so its kept retains
       are extra owners (retainClosureBoxExtraOwner). One stored into a field of its own object stays untagged
       (BOUND_TO_OWN_OBJECT_ATTR_NAME). rc too, USER DECISION 2026-12-13: a function-typed interface property's value
       bound to the interface's object took no tag and ran on a freed object; it takes the vtable's. The looped tests
       print rc's output, flat at 10000, 40000 and 1000000 rounds (49 MB, rc 60 MB; the property shape 45 MB, rc 45 MB).
       own_err_method_value_twice, own_err_method_value_used_after, own_err_borrow_bound_method,
       own_err_conditional_move_bound_method, own_err_conditional_move_old_view and own_err_interface_method_value_returned
       run under the flag.
     - 2026-12-13: readCountable's `keptBy` (a read's last use a call that keeps it, given a count of its own by
       retainKeptCountedArguments) excluded every constructor of an object made here, for the one that becomes a
       borrowing object (its field emptied and never released: a leak of every round's object, found in review,
       own_fallback_held_read_ctor_borrowing_loop). It now excludes only the constructor calls classifyBorrowingObjects
       made borrowing objects (run.borrowingObjectCalls). An object kept or leaving the function owns its field and
       gives that count back. This was what kept tests/raytrace.ts (the benchmark) refused under the flag as a closed
       program: `new Sphere(.., Surfaces.shiny)` of an exported module global, in the scene `defaultScene` returns. It
       now prints rc's output (exe: about 220 ms against rc's 320 ms). A looped test of an exported global given to
       such constructors, the global then assigned, is flat at 10000 and 40000 rounds (45.9 and 45.5 MB, rc 45.4 and
       45.5); own_fallback_held_read_ctor_borrowing_loop stays flat (46.0 MB, rc 45.5); a borrowing object's
       constructor given an exported global stays an error, as on main.
     - 2026-12-13: closures, PR 1 of 2 (design 2026-12-13-own-fallback-closures-design.md). A `const` an escaping closure
       captures by copy and that is used again (checkEscapingCopies), and a parameter or `this` captured by copy into an
       escaping closure (reportShapeOfSecondReference's box fill), are offered to the count instead of reported
       uncounted: rc's retain at the box fill is kept, an extra owner the box's release routine gives back. The
       counting machinery needed no change. Found on the way, a plain-own leak: a closure made by a parameter's default
       value (`f = () => a`) was never stored in the default's slot (settleOwnPatternDefaults took the call through
       the parameter for handing it on, and the cast of the bound function hid the new value), so its box leaked once
       per call (108 MB against rc's 44 MB, own_default_closure_loop); fixed, it is what kept `f = () => this`
       defaults (00tslang_issue_179) from staying flat once counted. own_fallback_closure_copy_loop is flat against
       rc at 10000, 40000 and 1000000 rounds (47.5 MB, rc 60 MB); five own error tests now run under the flag.
     - 2026-12-13: closures, PR 2 of 2: cells. decideEscaping counts a cell an escaping closure cannot take over
       (escapingCellCounted: captured from an enclosing function, taken in a loop, used after the capture, released on
       some paths only, or borrowed by a closure that does not escape and runs after; movesCellAway asks it too): the
       closure's `ts.RetainCell` is kept with OWN_COUNTED_ATTR_NAME, lowered under own to an extra owner of the cell
       (emitExtraIncRef), and the frame keeps its `ts.ReleaseCell`s; emitReleaseCell already honours extra owners. A
       closure storing or returning what it reads out of a cell keeps rc's retain for that place, counted
       (reportSecondReference). Not counted: a `for (let i ...)` variable own's MLIRGen leaves the loop's one because the
       body assigns it (OWN_LOOP_SHARED_BINDING_ATTR_NAME; counted, every closure saw the last value, 00tslang_issue_176),
       and a cell whose value is the caller's. own_fallback_closure_cell_loop is flat against rc at 10000, 40000 and
       1000000 rounds (48-49 MB, rc 61 MB); six more own error tests and seven tests/ programs run under the flag.
     - 2026-12-13: returned records (rule 3 of the records design lifted, USER RULING 2026-12-13). An object literal
       moved into a box that owns its fields, every field holding a parameter's value, a part of one (a value tuple
       taken apart) or a constant, keeps rc's whole-record retain, counted (countsLiteralOfParams): the box's release
       gives each field back, and with no fresh field nothing is counted twice. 00tslang_issue_173 and 01types_utility
       run under the flag; own_fallback_returned_record_loop is flat against rc at 10000 and 40000 rounds (49 MB, rc
       60 MB). A temporary literal holding a fresh value (rc_conditional_tuple_literal, a destructuring default) stays
       an error: own's IR has no retain for an element read out of it that outlives the fresh value.
     - 2026-12-13: a captured parameter that is assigned (countsParamCell). Its cell gets rc's form: a counted
       ts.RetainSlot on entry (countParamCells, after the real run), and ts.ReleaseCell not marked OWN_CELL_BORROWS.
       A cell given to a closure that is kept takes no count of its own: its callers move the value in (spec 76).
       00param_assigned_owned, 15references, 15references_capture, own_err_closure_param_assigned and
       own_err_closure_assigns_param run under the flag. own_fallback_assigned_captured_param_loop is flat against rc
       at 40000 and 400000 rounds (47 MB, rc 59 MB). A string parameter stays an error: own's front end already
       copies it into an owned local, whose retain is refused as a kept parameter (the string-copy repair's).
   - A repair that adds a retain adds the release on every path out, the unwind paths too. Where it cannot (a
     function with a `try`, for most repairs today; a held borrow's hidden local is given back there), the error stays.
4. **A site that cannot leave its value's operations whole stays an error,** and the guide (`docs/own-memory-model.md`,
   "Counted fallback") says so. Examples: where own's IR has no local and no retain to keep (constraint 5, and the
   table's "rc op to keep" column), a closure's cell, or a tagged union's payload.
5. **A family is proved when all of the following hold:**
   - its `own_err` tests compile with the flag, are added to `fallback_general_test` (warning expected), and print
     what gc prints;
   - each newly accepted program is looped 3000 and 30000 times, with its exit code and peak memory compared with
     rc's (a hold that is not given back before its value is made again grows with the loop);
   - `mm_fuzz.py --own-fallback` in plain, `--classes` and `--deep` modes, 300 seeds each, finds nothing;
   - the corpus sweep shows no file own accepts counted or changed. Compare every changed diagnostic, warnings
     included, not only errors and output.
6. **What the batches had to fix, to look for in each new family:**
   - a lent call result taken for its whole argument when it lends a part (#1178);
   - a `let` declared from a lent result keeping rc's release of a count own's callee never took (#1178, #1179);
   - a held count taken for the callee's (#1179);
   - a counted value given to a call that keeps it, with no count for the keeper (#1181).

   A string or an `any` is copied by another repair, never counted as well. Each family's tests include one.

## Left to the builder

- The exact bit widths, and where `extraShift` lives (`Defines.h` beside the existing markers).
- Which runtime (C/C++) routines release elements under own, and making each honor the word.
- How the real run is told a retain is kept (an attribute, `__own_counted`, is the proposal) and
  that the value's releases are fixed.
- Whether the warning location is the retain's or the original error's when they differ.
