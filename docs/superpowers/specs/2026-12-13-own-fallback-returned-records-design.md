# `--own-fallback=count`: returned records, and local records the count is not offered

Status: design, for approval. Date: 2026-12-13.

## Intent

`-mm=own --own-fallback=count` leaves every refusal of `-mm=own` to `-mm=rc`'s counting (USER RULING 2026-12-09). The
records design of 2026-12-11 counts a refused record made in a function as rc's record, but its rule 3 left a record
the function *returns* as an error. USER RULING 2026-12-13 ("Include returned") lifts rule 3. The user then picked
approach A: under the flag such a function's result is owned, as under rc.

The refusal is "an object literal that holds a value it owns is moved only into a local or returned as it is; -mm=own
cannot move it here yet", in five programs of tests/:

- **Returned, holding the caller's values:**
  - `path.ts`: `return { prev, key, typename }` of `addPath(prev, key, typename): Path`;
  - `01types_utility.ts`: `return { ...fieldsToUpdate }`;
  - `00tslang_issue_173.ts`: `<p>(a: p): W<p> => ({ a })`.
- **Local:**
  - `declarationsAndAssignments.ts`: a nested destructuring default, `let [a, [b, { x, y: c }] = ["abc", { x: 10, y: false }]] = ...`;
  - `rc_conditional_tuple_literal.ts`: a tuple literal read inside `?:`, `c ? (<[N, string]>[mk(i), "x"])[0] : null`.

## Today

- **The returned shape.** `addPath` builds the literal's tuple in a local (`ts.Variable` of a `ts.Constant`), stores
  each parameter into its field, retains the whole tuple (`ts.Retain`) as it is stored into the box (`ts.New`), and
  returns the box as `Path` (`ts.NewInterface`). Spec 32 makes such a box a borrowing record. Its fields borrow the
  parameters: `__own_record_borrowed_fields`, and a release routine that skips them. OwnershipSignaturePass gives the
  function the facts "the result is a record that borrows parameters i, j, k" (`localResultBorrows`: `borrows`,
  `record`, `OWN_RESULT_RECORD_ATTR_NAME`). Callers then hold the result as a borrow of their arguments.
  - Seen only in some callers' shapes: the same function is accepted when a caller's facts let the arguments outlive
    the result. What is refused depends on the program as a whole.
- **Under rc.** The whole-tuple retain counts every field; the caller owns the result and releases it, and the box's
  release gives the fields back.
- **The local shapes.** The record is refused by `reportShapeOfSecondReference`'s record branch
  (OwnershipInferenceDiagnostics.cpp, the `record && !isOwningVariable(record) && ... ConstantOp` test). That branch
  arms no subject, so `countRefusedRecords` (the 12-11 records machinery) is never offered the record.

## Goals

1. With the flag, a function returning a record literal it makes, whose fields hold its parameters' values (or values
   read out of them), has an owned result. The literal's box is an owning box (12-11 design, rule 1), and its
   whole-tuple retain is kept as an extra owner (`__own_counted`). Its callers take the result as a fresh owned
   object (rc's facts) and release it, and its ordinary release gives the counts back.
2. With the flag, the local record refusal (`reportShapeOfSecondReference`'s record branch) arms the record as its
   subject, so the 12-11 machinery counts it as rc's record (boxed or unboxed).
3. Each newly accepted program prints rc's output and is flat in memory when looped, against rc.

## Non-goals

- Plain `-mm=own`: unchanged.
- Records made by another function and kept (12-11 shape D, `OWN_RESULT_RECORD_ATTR_NAME` facts of a function the flag
  did not change): unchanged.
- Generators' state objects and `@lends`/`@record` declared facts (a declared fact is the author's promise; kept).

## Anti-goals

- A caller that still treats the result as a borrowing record while the callee's box now owns its fields: a double
  free. The facts and the box must change together, in the signature pass, before any function's inference.
- A count on a field the box's release does not give back (a leak), or an owning box whose literal's retain was erased
  (a double free).
- Changing rc.

## Approaches

**A. The result is owned, as under rc** (chosen, 2026-12-13). Under the flag, OwnershipSignaturePass gives such a
function rc's facts: no `borrows`, no `record`, a fresh owned result (`OWN_FRESH_RESULT`-like; the builder picks the
exact attribute). The literal becomes an owning box with its whole-tuple retain counted. Callers release the result
normally. This reuses the 12-11 owning-box rule, matches rc, and keeps the facts program-wide, since the flag applies
to the whole program.

**B. Keep the borrowing facts; each caller keeps its arguments alive while it holds the result.** Not chosen: it
spreads counting to every call site and is not rc's behaviour.

## Design (approach A)

- **Which functions.** Under the flag, a function (not a declaration, no declared `@lends`/`@record`/`@borrows`)
  whose computed facts say "a boxed record borrowing parameters", where every returned value is a literal box made in
  the function. An unboxed record result (`OWN_RESULT_RECORD_UNBOXED_ATTR_NAME`) is included only if the 12-11
  unboxed counting reaches it; otherwise it stays an error.
- **The facts.** (Superseded by "Corrections" item 1: the signature pass is not changed.) Computed once in the signature pass's fixpoint (`computeFacts`), before the facts are written: such a
  function's facts become those of a function returning a fresh object. Callers, callback families (`shifted.record`)
  and exported functions' facts follow from that. A mark on the function (or on its literal box) tells the inference
  pass to count the box.
- **The box.** In the function's inference, the marked literal box is turned into an owning box exactly as the 12-11
  design's rule 1 does for a refused boxed record: borrowed-field marks removed, ordinary descriptor, whole-tuple
  retain kept and `__own_counted`. The record report is then never emitted for it.
- **Warning.** The usual "-mm=own counts this object here (--own-fallback=count)" at the literal.
- **Local shapes.** `reportShapeOfSecondReference`'s record branch arms the record (`fn.armedSubject`) under the flag
  so that `countRefusedRecords` counts it. Any shape that machinery refuses stays an error.

## Tests

- `own/own_fallback_returned_record_loop.ts`, under rc and the flag:
  - a `Path`-like record built from parameters and returned, chained (`addPath(addPath(undefined, 1, "a"), "b", ...)`);
  - a spread of a parameter into a returned literal;
  - a generic arrow returning `({ a })`;
  - one returned from a function with a `try` and a throw;
  - each read after a `churn()` of 64 objects.

  Memory flat against rc at 10000 and 40000 rounds, and 1000000 for the throw shape.
- `own/own_fallback_local_record_loop.ts`: the destructuring default and the conditional tuple literal shapes.
- The five tests/ programs, checked against rc and looped. Each own error test that now runs under the flag joins
  `fallback_general_test`'s run list, with its output checked against rc.
- Full gate. The PR opens after the targeted tests pass, and the gate's results are added later (USER 2026-12-13).

## Corrections after the builder check (2026-12-13)

The builder check found that the "returned" refusals do not come from record facts. This changes how goal 1 is built,
not what it means (the result is owned, as under rc; approach A).

1. **The returned shape is callee-local.**
   - **Already accepted:** a function whose facts say "a boxed record borrowing parameters" already compiles under the
     flag (`mk(c) { return { a: c } }`, a chained `addPath`). Changing such facts would count values own accepts,
     which the fallback never does. So **the signature pass is not changed**.
   - **What is refused:** a literal whose box is *owning* (no `__own_record_borrowed_fields`: the box was not
     classified as borrowing, `objectLeavesFunction`, a function used as a value, an object type) and whose fields
     hold values the function does not own (its parameters, or values read out of them). The whole-tuple
     `ts.Retain` at the store into the box would move them in. Its callers already take the result as owned.
   - **The fix:** under the flag, rc's count is kept for those fields only - one counted retain per field whose value
     the function does not own, as the 12-11 design was built (its "As built" section: keeping the whole-tuple retain
     leaked the fresh fields). Fresh fields move in as own already moves them.
   - **The record report** at OwnershipInferenceDiagnostics.cpp:679 is then not emitted for that literal.
2. **The local shapes need a mechanism of their own:** an owning temporary tuple holding a fresh value
   (`(<[N, string]>[mk(i), "x"])[0]` inside `?:`, a destructuring default), never moved into an owning local. Arming
   the report reaches nothing, because `countRefusedRecords` only sees marked literals. They are a second step: the
   temporary is counted as rc counts it (its retain where it is read, its release at the end of the expression's
   scope), or, if that does not fit the inference cleanly, they go to a follow-up named in the PR.
3. **Success is judged per shape.** `path.ts` (`curr = curr.prev` in a loop, a record field read reassigned) and
   `declarationsAndAssignments.ts` (rest elements, `let [...a0] = v`) have other refusals, outside this family. The
   shapes named here must compile and match rc; those files may stay errors, and the PR names what is left.
4. **Tests that fail first.** The chained-`addPath` test already passes; the tests use the refused shapes: a literal
   returned from a function used only as a value (`f = <p>(a: p) => ({ a })`), an object-typed literal holding a
   parameter's fields (`return { ...fields }`), and a box made owning because one caller passes `undefined` (path.ts's
   `addPath` with one caller).

## Left to the builder

- The exact fact representation (an existing fresh-result attribute or a new mark) and where the box is turned owning
  (the signature pass or the inference pass), provided both change together.
- Whether a function returning both a literal box and something else (a parameter itself, a borrow) is in scope. If
  rc's facts cannot describe it, it stays an error.
