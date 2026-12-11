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

| Repair | As a decision | Applied by |
| --- | --- | --- |
| `countRefusedValues`, `collectSilentCounts` | already are (`fn.countedValues`, `fn.silentCounts`) | - |
| `markMergeShares`, `countUninitializedLets` | **yes**: "this retain is a merge share / counted" - a set of ops, read through `hasFact`, instead of attributes set then taken off | the real run's `markCountedRetains`, which sets `OWN_COUNTED_ATTR_NAME` today |
| `countLetsUsedAfterCalls`, `retainKeptCountedArguments`, `addLentResultCounts` | **yes**: "a counted retain of value V right after / before op O". The analysis reads it as a counted retain that `keepCountedOps` keeps; nothing reads the retain's own operands except as V's count | the rewrite, after `toErase` |
| `joinViewRetainPairs` | **yes**: "these pairs go" - the analysis already ignores what is in a set like `toErase` | the erasure loop |
| `makeStringCopies` | **partly**: "the retain R becomes a copy for its use U". The analysis must then treat U's operand as a fresh value, not as R's. Today it sees the `ts.StringCopy` op. A decision needs every reader of "is this a fresh value" (`ownsHeap`, `isFresh`, the place-read checks) to ask the table. That is many readers | the rewrite |
| `splitBorrowingLets` | **no, not cheaply**: the holder is a new slot with stores, loads and releases at the exits. The real run decides the slot like any other (`decideSlot`), which walks its users. A decided-but-absent slot would need a model of its users in every slot analysis | stays a rewrite |
| `holdRefusedBorrows` (`holdReadUntilExit`, `countFoldedConstRead`) | **mostly not**: the same hidden local as `splitBorrowingLets`, and rc's retains of a borrowing `let`'s store erased (data). The "this read is held" part is a decision (`fn.heldUnits` already is). The local is a rewrite | stays a rewrite, with its decision as data |

## 4. The repairs that must stay rewrites between the runs

Two kinds, both because the real run's slot analysis must walk the new ops:

1. **New owning locals**: `splitBorrowingLets`' holder and `holdReadUntilExit`'s hidden local. A slot is decided
   from its users (`decideSlot`, `checkLetHolders`, the edge releases at its exits). One that is not in the IR has
   no users to walk. Modelling them in a table means a second representation of a slot, which is worse than the
   rewrite.
2. **`makeStringCopies`**, until the "fresh value" readers ask a table. That is possible, but wide: it is the step
   to take only if a measurement shows the copies' rewrite costs a second run that would otherwise go.

Everything else can be a decision that the analysis reads and the rewrite applies once.

## The target

```cpp
// what the runs of one function decide, applied once after the real run (apply)
struct Decisions
{
    // units counted (today fn.countedValues, fn.countedOrder): every op of theirs keeps rc's form
    llvm::DenseSet<mlir::Value> counted;
    llvm::SmallVector<mlir::Value> countedOrder;
    // rc's retains that are a merge's share / counted (today the attributes markMergeShares sets)
    llvm::DenseMap<mlir::Operation *, mlir::Value> shareRetains;
    // a counted retain to put after (or before) an op, of a value (countLetsUsedAfterCalls,
    // retainKeptCountedArguments, addLentResultCounts)
    struct AddedRetain { mlir::Operation *at; bool after; mlir::Value value; mlir::Attribute kind; };
    llvm::SmallVector<AddedRetain> addedRetains;
    // ops that go (today toErase, and joinViewRetainPairs' pairs)
    llvm::SetVector<mlir::Operation *> erased;
    // reads held until the exit (fn.heldUnits): the decision; the hidden local stays a rewrite
    llvm::DenseSet<mlir::Value> held;
};
```

- **Filled by**: `counted`, `shareRetains`, `addedRetains` and `held` by the repairs between the runs (as now, but
  as data); `erased` by the real run, as `toErase` is today.
- **Read by**: the real run's analysis, through `hasFact`-style questions. `keepCountedOps` keeps an added retain as
  it keeps a counted one; the checks see a counted unit as counted.
- **`apply(Decisions)`**, after the real run: creates the added retains, sets `OWN_COUNTED_ATTR_NAME` and the share
  attributes, erases `erased`. It runs where `toErase` is erased today. The steps after that (`placeEdgeReleases`,
  the select releases, `copyRepeats`) are unchanged.

**What still needs a second run of the analysis.** The real run must still follow the repairs that stay rewrites
(the split `let`s' holders, the held reads' locals, the string copies), because it decides their slots. Of the three
runs today:
- **The trial run** goes once `holdRefusedBorrows`' decision ("this read is held") is data and the hidden local is
  made after the real run. The real run would then have to see the local as present, which brings back the
  question of point 4.1. So the trial run stays unless the hidden local can be decided without its slot. That
  needs a measurement first: how often `decideSlot` reaches a hidden local at all.
- **The dry run** stays: it is how the analysis learns which repairs it needs. With decisions as data, the dry
  run's job becomes "fill `Decisions`". The real run is still a second `analyze` over an IR that has the rewrites
  of point 4.

So the honest gain is smaller than "one analysis, one rewrite":
- Four repairs become data: the merge shares, the added retains, the joined pairs, the held units.
- Their attributes no longer have to be taken off.
- Two kinds of rewrite remain between the runs.
- The number of runs does not change until point 4.1 has an answer.

## For the user

This note is the plan's Step 3 stop: please read it before Task 5 is planned in detail. The question it leaves is
whether to build the four data-only decisions (a cleaner order of work, no change in the number of runs), or to
stop Stage 2 here. Stage 1 (state in two structs, no attributes from a dry run) has already given the safety the
plan was for.
