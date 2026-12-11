# `OwnershipInferencePass`: decisions as data - design note

Task 4 of [the inference-driver plan](../plans/2026-12-10-own-inference-driver.md), written from the code as Stage 1
leaves it (2026-12-11): the state of a run in `RunState run`, of a function in `FunctionState fn`, and a dry or trial
run's attributes in `run.facts` (`setAttrTracked`, `hasFact`). The order of the runs and the repairs is the model's
(own-rules.md, "The decision order") and does not change here: the question is only where each decision is kept.

## 1. What `analyze` changes in the IR

`analyze` runs the same steps in every run. A dry or trial run returns after the checks (`if (dryRun) return
failures == 0`, after `checkLetHolders`); the real run goes on to the rewrite.

**In every run, the dry runs included:**

| Function | What it changes | Taken back |
| --- | --- | --- |
| `releaseKeptParamsAtExits` (KeptParams) | a `ts.ReleaseSlot` of a kept parameter's slot at each exit (`exitReleases`) | in a dry run, by the scope exit in `analyze` (erased again) |
| `decideParam` (KeptParams) | a `ts.ReleaseSlot` before a `throw` (`exitReleases`) | the same |
| `classifyLiteralCaptures` (Closures) | `OWN_BORROWED_CAPTURE_FIELDS_ATTR_NAME` on a literal's `ts.New`, set with `setAttr`, not tracked | never: each run sets it again, from the same facts. It is the one attribute a dry run leaves. Harmless while the classification gives the same answer in every run. It is the first thing to move into `run.facts` if it ever does not |
| the 21 `setAttrTracked` calls (Closures, KeptParams, Moves, Records) | a dry or trial run: `run.facts` only (Stage 1, Task 3) | when the next run starts |

So a dry run does change the IR. Every op it creates, it erases again before it returns: the kept parameters'
releases. With `classifyLiteralCaptures`' attribute, that makes it the IR before the run.

**In the real run only (the rewrite):**

- `classifyArgumentArrays`: a shallow `ts.Release` of an array given to a rest parameter (`!dryRun`).
- `classifyBorrowingObjects` (Records): `OWN_BORROWED_OBJECT_FIELDS_ATTR_NAME` on a borrowing object's `ts.New`.
- `checkPlaceRead` (PlaceReads): `ts.TakeOutOfField`, and a `ts.Default` stored into the field taken from (7 ops,
  all `!dryRun`).
- `decideClosures`: a held read's capture retain erased (`countsFallback && !dryRun`, `holdReadUntilExit`).
- `analyze` itself, after the checks: the moved handles' releases, `keepCountedOps`, `placeEdgeReleases` (5
  creates: the releases on the edges a move does not take), `dropUnboxedRecordCounts`, a select's other value
  released (`run.selectMoves`: an `arith.select` and a `ts.Release`), `addLentResultCounts` (a retain after a call,
  counted), then every op in `toErase` erased, then `stripFacts`.

`toErase` is filled by `decideRetains`, `decideSlot`, `decideParam`, `decideClosures`, `decideEscaping`,
`checkPlaceRead`, `checkLetHolders`, `dropUnboxedRecordCounts`, `movesOf`, `checkSlotMove`, `borrowWith`, `tryBorrow`
and `movesOnExclusivePaths`. It is already a decision held as data: the only erasure is the loop at the end.

## 2. What the repairs change

Between the dry run and the real run (`runOnFunction`), only where the dry run failed:

| Repair | What it changes | Kind |
| --- | --- | --- |
| `countLetsUsedAfterCalls` | a `ts.Retain` after a call (`OWN_LENT_COUNT_ATTR_NAME`), the `let` counted | **creates an op** |
| `markMergeShares` | `OWN_MERGE_SHARE_ATTR_NAME` and `OWN_COUNTED_ATTR_NAME` on rc's retains | attributes |
| `countUninitializedLets` | takes those two off again where the `let` is counted whole | attributes |
| `collectSilentCounts` | nothing in the IR (`fn.silentCounts`) | data |
| `countRefusedValues` (the flag) | nothing in the IR: the units it counts go into `fn.countedValues` | data |
| `makeStringCopies` | a string's retain rewritten into a `ts.StringCopy` for its one use (9 creates, the retain erased) | **creates ops** |
| `retainKeptCountedArguments` | a `ts.Retain` before a call that keeps a counted argument | **creates an op** |
| `splitBorrowingLets` | a hidden owning local (`ts.Variable` with `OWN_LET_HOLDER_ATTR_NAME`), its load and store, its `ts.ReleaseSlot` at the exits; the `let` goes on borrowing | **creates ops** |
| `joinViewRetainPairs` | a view's retain and release erased in pairs | erases ops |

After the trial run (the flag, or plain own's overwrite counts): `holdRefusedBorrows` and the functions it calls:
- `holdReadUntilExit` (6 creates: a hidden local, its store, a counted retain, its releases at the exits).
- `countFoldedConstRead` (7 creates).
- rc's retains of a borrowing `let`'s store, erased (`borrowerRetainsOf`).

After the real run (`copyRepeats` in `runOnFunction`): `copyRepeatedTupleStrings` and
`holdFieldObjectsAcrossReassign` create ops. `releaseCellReads` creates a release and erases a read nothing uses.
They run once, after the last analysis, so nothing has to see them.

**Ops the next `analyze` must see as if MLIRGen had made them.** These are the repairs the real run's
classification and checks have to read:
- `splitBorrowingLets`: the holder is a new owning local, whose slot the real run decides like any other.
- `makeStringCopies`: the copy is a new value with its own uses, and the retain it replaced is gone.
- `holdReadUntilExit` and `countFoldedConstRead`: a counted retain and a hidden local.
- `countLetsUsedAfterCalls` and `retainKeptCountedArguments`: a counted retain that `keepCountedOps` must keep.
- `joinViewRetainPairs`: what it erased must not be decided again.

## 3. Can each repair be a decision?

A first draft of this section (2026-12-11) answered "yes" for four repairs. It was checked before anything was built,
and the answer is no for three of them and "already" for the fourth. The reason is the same for all three: a decision
that must live from the repairs to the end of the real run cannot be keyed by an op's address.

**What a pointer table cannot do that an attribute does.** Stage 1's `run.facts` is safe for two reasons:
- It lives for one run only.
- The three names queried through it are on `ts.Store`, `ts.Cast` and `ts.CreateArray`, which nothing erases in that
  window.

A decision of the repairs must survive the trial run and the real run, and that window holds:
- every eraser of retains: `makeStringCopies`, `joinViewRetainPairs`, `holdRefusedBorrows` (`borrowerRetainsOf`),
  `decideClosures`, and the real run's `toErase`;
- creators of new `ts.Retain` ops: `retainKeptCountedArguments`, `holdReadUntilExit`, `countLetsUsedAfterCalls`.

An erased retain's address can be reused by a new one, and the table then answers for the wrong op, with no
dereference to catch it. An attribute dies with its op. The identity harness cannot rule this out: zero differences
shows only that the tests did not hit a reused address.

| Repair | As a decision | Why |
| --- | --- | --- |
| `countRefusedValues`, `collectSilentCounts` | already are (`fn.countedValues`, `fn.silentCounts`) | - |
| `holdRefusedBorrows`' "this read is held" | already is (`fn.heldUnits`) | the hidden local stays a rewrite (point 4) |
| `markMergeShares`, `countUninitializedLets` | **no** | `OWN_MERGE_SHARE_ATTR_NAME` is read by `isFreshMerge` (`OwnershipFacts.h`), a free function behind `isFresh`, which MLIRGen, the signature pass, `OwnedReturnConsumptionPass` and eight inference files call. A table in the pass is out of their reach. Nor can `countUninitializedLets` filter the shares before they are marked: it decides through `countedGroup`, which reads the shares (`isMergeShareUse`) |
| `countLetsUsedAfterCalls`, `retainKeptCountedArguments`, `addLentResultCounts` | **no** | a retain that is not in the IR is invisible to every walk of a value's users, and the real run decides from those walks (`borrowerRetainsOf` looks for `OWN_LENT_COUNT_ATTR_NAME` on real retains). Kept as data, it would also need the pointer table above |
| `joinViewRetainPairs` | **no gain** | the pairs it erases are retains and releases in the same window; as a set, the pointer problem again, and it removes no run |
| `makeStringCopies` | **no** (as before) | every reader of "is this a fresh value" would have to ask a table |
| `splitBorrowingLets` | **no** (as before) | the holder is a new slot the real run decides from its users |

## 4. The repairs that must stay rewrites between the runs

All of them, apart from the three that are already data. The two kinds of point 4 of the first draft stay:
1. **New owning locals**: `splitBorrowingLets`' holder and `holdReadUntilExit`'s hidden local.
2. **`makeStringCopies`.**

To those add the marks and retains the repairs put on the IR (`markMergeShares`, `countUninitializedLets`, the added
counted retains, `joinViewRetainPairs`). They are rewrites because the IR is where every reader, inside the pass and
out, can see them, and where they go when their op goes.

## The target

No `Decisions` struct. The first draft proposed one with `shareRetains`, `addedRetains`, `erased` and `held`. The
first three are op-pointer tables across the erasures above. The last already exists as `fn.heldUnits`.

What Stage 1 gave stays the target:
- the state of a run and of a function in one struct each;
- a dry or trial run's facts in `run.facts`, for one run only;
- the identity harness, which any later change to the order of work must pass at zero differences.

**The number of runs.** Nothing here removes one:
- **The dry run** is how the analysis learns which repairs it needs.
- **The trial run** sees what the repairs left refused.
- **The real run** decides the slots of the locals the repairs made.

A run could go only if a held read's hidden local could be decided without walking its slot. That is a change to
the model, not to where decisions are kept. It needs a measurement first: how often `decideSlot` reaches a hidden
local at all.

## Measurement: does the real run reach a hidden local? (2026-12-11)

A scratch build (never merged) reported, in the real run, about every hidden local made between the runs
(`holdReadUntilExit`) and every split `let`'s holder (`splitBorrowingLets`):
- whether `decideSlot` was given its slot;
- how many of its ops the real run erased;
- whether the real run added uses of it.

Run over every test (`tests/`, `own/`) and the corpus, 3,593 files, under `-mm=own` and under `-mm=own
--own-fallback=count`:

| | Hidden locals (held reads) | Split `let`s' holders |
| --- | --- | --- |
| Made, with the flag | 209, in 136 files | 12, in 7 files |
| Made, plain own (overwrite counts) | 33, in 23 files | 9, in 6 files |
| Given to `decideSlot` | **0** | **0** |
| Ops erased by the real run | **0** | **0** |
| Uses added by the real run | **0** | **0** |

So the real run decides nothing about either kind of local: it leaves each as the repair made it. The first half
of the condition above holds on everything measured.

**What the measurement does not show:**
- **Their effect on everything else.** The real run might still decide other values differently because the
  local is there: its store is a use of the held value, and walks over that value's users see it. Answering that
  needs the experiment itself. Make the hidden local after the real run, from `fn.heldUnits`, and compare with
  `own_ir_identity.py`. Zero differences there would mean the local can be a decision applied at the end.
- **Hidden locals the real run makes itself.** `decideClosures` calls `holdReadUntilExit` with `!dryRun`; those
  locals are made during the run, not before it, and were not counted.
- **Whether a run then goes.** Making the local late does not by itself remove the trial run: the trial run is how
  the pass learns, before the real run, which reads the repairs left refused. Removing it would also need the real
  run to hold such a read where it reports it, as `decideClosures` already does for one case.

## Experiment: the hidden local made after the real run (2026-12-11)

A scratch build (never merged) kept `holdReadUntilExit`'s decision (`fn.heldUnits`, `fn.countedValues`) where it is
made. Behind a switch (`TSLANG_DEFER_HOLD`), it made the hidden local's ops - the counted retain, the store, the
releases - only after the real run's `analyze`, for the reads held before the real run.

**Identity harness.** With the switch off: 0 differences, so the restructure alone changes nothing. With it on: 39
of 2,240 files differ, every one only in where `addLentResultCounts`' retain (`__own_lent_count`) stands relative to
the hold's ops. That is the same ops in another order, and both orders keep the counts.

**Run time.** With the switch on:
- `ctest -R own`: 3,824/3,824.
- `mm_fuzz.py` plain, `--classes`, `--deep`, and `--own-fallback` plain: 0 failures (300 seeds each from 1470000).
- `--own-fallback --classes`: **10 crashes**; `--own-fallback --deep`: **7 crashes**. All 17 run cleanly with the
  switch off, on the same build.

**Why.** The smallest is `k10.setN(k10.head())` in a loop, with `head()`'s result held:
- With the hold's ops in the IR, the real run keeps three retains of the result: the lent count, the hold's own,
  and rc's retain for `setN`, which keeps its argument.
- Without them, it erases the third. `setN` then keeps a value nobody counted for it, and the field's next
  overwrite frees it twice.

So the hidden local, which the real run never decides itself (the measurement above), still changes how the real
run decides **other** ops: its retain and store are uses of the held value, and the argument's retain is decided
from those uses.

**Answer.** The hidden local cannot be made after the real run. The condition for removing a run does not hold, and
the trial run stays. The identity harness alone would not have shown this: the tests do not have the shape. Fuzzing
did.

## For the user

The first draft of this note asked whether to build four data-only decisions, and the answer was to build them.
Checked before building (2026-12-11), three of the four would trade an attribute, which dies with its op, for a table
of op addresses that lives across erasures and creations of retains. That is a hazard the harness cannot see, for
no removed run. The fourth already exists.

The measurement found that the real run never decides, erases or adds to a hidden local. The experiment that
followed found that the local still shapes the real run's decisions about the held value's other uses: made late,
17 fuzz programs crash. So no run can go, and Stage 2 stops here. Stage 1 (state in two structs, no attribute from
a dry run, the identity harness) is what this plan delivers.
