# `--own-fallback=count`: closures counted as rc counts them

Status: design, for approval. Date: 2026-12-13.

## Intent

`-mm=own --own-fallback=count` leaves every refusal of `-mm=own` to `-mm=rc`'s counting (USER RULING 2026-12-09, the
general rule). After method values (#1347), the largest group the flag still refuses is closures: about 27 programs of
the test corpora. Plain own refuses them by design (USER RULING 2026-11-13: a value an escaping closure captured is the
closure's from the capture on), and the reports are "uncounted" (`reportingUncounted`): the flag never offers them to
the count. This design counts them as rc does. The user picked approach A and two PRs (2026-12-13).

## The three refusals

1. **A value captured by copy and used again** (`checkEscapingCopies`): `const s = mk(); c.onTick = () => s.seen++;
   print(s.seen)`. Plain own moves `s` into the closure's box; the read after is "'s' is captured by a closure that
   escapes, and is still used here". About 12 programs (`own_err_closure_escape_used`, `00owned_closures`, ...).
2. **A value the function does not own put into an escaping closure** (`reportCaptureNotOwned`,
   `reportEscapingCellNotOwned`): a parameter (`return () => c.x`), `this` in a default (`f = () => this`), a value
   captured from an enclosing function. "a closure that escapes owns what it captures, but -mm=own cannot move .. into
   it". About 9 programs.
3. **A captured variable (a cell) assigned or used after the closure escapes** (`decideEscaping`'s cell path): `let i =
   1; handlers.push(() => i); i = 2`. rc keeps the variable in a heap cell; each closure holding it retains the cell
   (`ts.RetainCell`), each end releases it (`ts.ReleaseCell`). About 6 programs.

## Today, under rc and under own

- **rc.** The box of a closure is a heap block; filling it retains each copied value (`ts.Retain` before the box's
  field store) and each cell (`ts.RetainCell`); the box's release routine (`getOrCreateCaptureBoxReleaseRoutine`)
  releases the copies and the cells. The local keeps its own count.
- **Own.** The box owns its copies and cells: inference erases the fill's retain (`closure.retains`, decideEscaping /
  the copy path) - the value moves in - and refuses any use after.
- **Counts under own.** A copied value is an object, string or array: a retain the flag keeps
  (`OWN_COUNTED_ATTR_NAME`) lowers to an extra owner (`emitExtraIncRef`), and the box's release routine's release of
  the field honours it (`emitIfLastReference`). A cell is a heap block with a header word too: `emitReleaseCell` already
  uses `emitIfLastReference`, so it honours extra owners. Only `RetainCellOpLowering` refuses under own ("ownership
  inference left a retain behind").

## Goals

1. With the flag, each of the three refusals is counted as rc counts it: rc's retain at the box fill (of the value,
   or of the cell) is kept as an extra owner, and the box's release, and the cell's, give it back.
2. Each newly accepted program prints rc's output and is flat in memory when looped (10000, 40000, and 1000000 for a
   shape with a throw), against rc.
3. Two PRs: PR 1 counts copies (refusal 1) and values the function does not own (refusal 2, the copy captures); PR 2
   counts cells (refusal 3, and refusal 2's cell captures).

## Non-goals

- Plain `-mm=own`: unchanged; its rulings stand.
- A closure value itself used after it was moved (the box as a value given to two owners): not one of these refusals.
- Generators' state boxes (`fillsGeneratorField`, `borrowsGeneratorField`): unchanged.
- `Shared<T>` rewrites (approach B).

## Anti-goals

- A capture counted where the box's release does not give the count back, or a fill whose retain is erased while the
  value is counted: a leak or a double free. The looped tests decide.
- A counted value's group that also holds a closure box as a member (`mayHoldDescriptorField` for function-typed
  fields stays as it is: an object with a closure field reached from a counted value stays refused,
  `own_fallback_value_closure_stays_error`).
- Changing rc.

## Approaches

**A. Keep rc's counts on what the closure captures** - chosen (2026-12-13). Where rc retains a captured value or cell
into the box, the flag keeps that retain as an extra owner; the box's release, or the cell's, gives it back. Same
mechanism as an object literal's field (#1315: `literalFieldStore`, a field retain in `keepCountedOps`) and method
values (#1347).

**B. Turn captured objects into `Shared<T>`** automatically. Not chosen: changes types and code broadly, and departs
from rc's behaviour.

## Design (approach A)

### PR 1: copies and values the function does not own

- **Offer the report.** Under the flag, `checkEscapingCopies`' "captured by a closure that escapes, and is still used"
  and the copy captures of "cannot move .. into it: its value is the caller's" (`reportCaptureNotOwned` on a box fill)
  arm the captured value's root (`fn.armedSubject`), as the other counted reports do, instead of `reportingUncounted`.
  `countRefusedValues` is offered its group.
- **The box fill is a counted place.** A box fill (a `ts.Store` into a `ts.PropertyRef` of a capture box,
  `closureOfBox`) is to a counted value what `literalFieldStore` is (#1315): the group is not refused for it, and
  `keepCountedOps` gives the value a counted retain right before the fill (rc's retain there, kept, or a new
  `ts.Retain` marked `OWN_COUNTED_ATTR_NAME` if own erased it). The box's release routine releases the field, giving
  that count back.
- **Parameters and `this`.** A parameter's slot is countable today (`isParameterSlot`); its group's retain at the fill
  is an extra owner of the caller's object. `this` (member `this` in a default value or a method) the same: rc's retain
  of `this` into the box is kept.
- **Escape analysis stays.** The closure still escapes and owns its box; only the captured value's ownership changes.

### PR 2: cells

- **Offer the report.** Under the flag, `decideEscaping`'s "used after escaping capture" for a cell and
  `reportEscapingCellNotOwned` arm the cell (the `ts.Variable` with `captured = true`) as the subject.
- **Count the cell.** A cell is a unit of its own: rc's `ts.RetainCell` at the fill and every `ts.ReleaseCell` are
  kept, the retain marked `OWN_COUNTED_ATTR_NAME`; `RetainCellOpLowering` under own lowers a counted one to an extra
  owner of the cell (`emitExtraIncRef` on the cell pointer) instead of the error. The cell's contents stay the cell's
  own (released with the cell's last owner), so the outer function's reads and stores of the variable go through a
  live cell.
- **A cell holding a value the function does not own** (a parameter captured by a closure that assigns it, a cell
  captured from an enclosing function): the cell's contents need rc's retain of the value into the cell, kept as
  counted; if the looped tests show a leak or double free, that shape stays an error with a stays-error test.

## Tests

- PR 1: `own_fallback_closure_copy_loop.ts` under rc and the flag: a const object captured and used after
  (`own_err_closure_escape_used`'s shape), captured by two closures (`own_err_capture_two_closures`), a parameter
  captured and returned (`return () => c.x`), one in a function with a `try` and a throw; each read after a `churn()` of 64 objects. Memory flat against rc at 10000, 40000, and 1000000 for the throw.
- PR 2: `own_fallback_closure_cell_loop.ts` under rc and the flag: a captured `let` assigned after the closure escapes
  (`00tslang_issue_174`), pushed into an array of handlers (`own_err_closure_escape_twice`), nested captures (`glb =
  glb + a`), a closure returning a captured object `let` (call 1), a `let` captured by two closures and never
  reassigned (`00owned_closures`), with a throw.
- Each own error test that now runs under the flag joins `fallback_general_test`'s run list, after its output is checked
  against rc and it is looped flat.
- Full gate per PR; the PR opens after the targeted tests pass, the gate's results added after (USER 2026-12-13).

## Calls made after the builder check (2026-12-13)

1. **The refusal inside the closure's own body** ("a value that borrows a captured variable cannot be stored, returned
   or captured", when a closure returns or stores a captured `let` holding an object: `handlers.push(() => i)` of an
   object `i`, `const f = () => s; return f`) is in PR 2, by the general rule. It is decided in the closure's own
   function from what that function sees (a read through a cell field of its box returned or stored keeps rc's retain,
   counted) - never by reading another function's body (#1301).
2. **`this` and closure-holding classes.** The anti-goal wins: an object whose class may hold a function-typed field
   stays refused for counting (`mayHoldDescriptorField`). The `this`-in-a-default test is dropped from PR 1; the
   `this` shapes the builder tried already compile (plain own accepts `f = () => this.x`; the flag already counts
   `f = () => this`).
3. **A captured `let` is a cell** whether or not it is assigned again, so those programs (`00owned_closures`' `let
   shared`, ...) are PR 2's. PR 1 is a captured `const` (a copy) and a parameter or `this` captured by copy.
4. **A counted cell is a counted unit of its own kind** in the existing machinery (`countedUnitOf` /
   `countRefusedValues`), with the same warning ("-mm=own counts this object here"). A cell is never counted while a
   group of its contents is counted too (two owners): such a function stays an error. A cell holding a number counts
   the cell, not the number.
5. **Cycles.** As everywhere under the flag, a cycle rc leaks (a closure capturing the object that keeps it) is
   accepted with the existing warning "a cycle through it is never freed"; "flat against rc" means the same memory as
   rc. The looped tests use shapes without cycles.
6. **Where refusal 2 comes from.** The copy captures' "cannot move .. into it: its value is the caller's" is reported by
   `reportShapeOfSecondReference`'s box-fill branch, which returns before the parameter arming
   (`fn.armedSubject = fn.shapeSubject`); PR 1 arms it there. `decideEscaping`'s reference-fill path
   (`reportCaptureNotOwned(move, "this value")`) is changed only if a corpus program needs it.

## Left to the builder

- Where the box-fill counting sits (beside `literalFieldStore`, or in the closures file).
- Whether the copy path's report is offered from `checkEscapingCopies` directly or through a shared helper with the
  cell path.
- Which of the ~27 programs are in reach of each PR; any that need more go to a follow-up, named in the PR.
