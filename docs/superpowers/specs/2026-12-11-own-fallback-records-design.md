# `--own-fallback=count` for records: a refused record counts its fields, as under `-mm=rc`

2026-12-11. Status: **approved as proposed** (USER RULING 2026-12-11): a refused record is counted as rc's
record; boxed and unboxed records in one change; records returned or made by another function are left
to the signature-pass family.

## What is refused today

With `--own-fallback=count`, most of what `-mm=own` refuses becomes a count and a warning
([the fallback design](2026-11-22-own-rc-fallback-design.md), "Adding a family"). A *record* that
outlives what it borrows is still an error. A record is:

- **A boxed borrowing record** (spec 32 of the own design). An object literal seen as an interface
  (`{ start: this.pos, dir: new V(1) }` as a `Ray`). Its box is owned. Its *borrowed* fields
  (`__own_record_borrowed_fields`) are skipped by its release routine (a descriptor variant
  `r<i>...`, `tsrelrec_*`, picked by the value's tag).
- **An unboxed record** (spec 36). A tuple: a `@value` interface or class, or a type literal, that
  holds borrows and owns nothing. It has no box, and own erases every count of it
  (`dropUnboxedRecordCounts`).

The kinds in the table are read from each test's source (`@value` or a type literal: unboxed; an interface
literal: boxed). Under the approved object-literal design (`2026-12-11-object-literal-references-design.md`,
branch `object-literal-references`), an object literal or object type becomes a boxed reference. After
that change, only named tuples and `@value` types stay unboxed records, so `record_literal_let_field`
moves from B to A.

What it borrows bounds every use of it. Stored, returned, kept or captured past that bound, it is
refused ("'r' borrows 'v' and cannot be stored, returned or captured", "a value that borrows 'n'
cannot be stored, returned or captured"). The fallback leaves it refused on purpose:
`countedGroup` refuses any value that goes into a record held by value (`intoRecord`), because rc
counts that field with a retain of the whole record, which own erases.

The record refusals in the `own_err` tests, by shape:

| Shape | Kind | Tests |
| --- | --- | --- |
| A. Escapes this function's bound: kept by a call, stored, pushed | boxed | `borrowing_record_kept_arg` |
| A'. Returned, borrowing a local the function frees | boxed | `borrowing_record_returned_local` |
| B. Escapes this function's bound | unboxed | `value_record_field_stored`, `value_record_global`, `value_record_captured`, `record_literal_let_field` |
| C. A field it borrows is written (`r.start = new V(7)`, or a callee's `p.v = ...`) | boxed | `borrowing_record_field_written`, `record_field_overwritten` |
| D. Made by another function (its result facts say "record") | both | `borrowing_record_stored`, `value_record_stored`, `value_record_field_written`, `optional_record_field_kept`, `borrowing_record_open` |

## How `-mm=rc` counts the same programs

Under rc a record is an owner like any object. Seen in rc's IR (`--emit=mlir-affine -mm=rc`):

- **Boxed:** `s.take({ start: this.pos, dir: new V(1) })` builds the literal's tuple, then retains
  the whole tuple (`ts.Retain` of it) as it is stored into the box (`ts.New`). That one retain
  counts both fields, the borrowed `this.pos` and the fresh `V`. The box is retained for the call
  that keeps it, and the temporaries are released after the call. rc also retains the read of
  `this.pos` and releases it after the call (a temporary's count); own has neither, and needs
  neither. **Own's IR before inference already holds the whole-tuple retain** (`--own-skip-inference`),
  so keeping it adds no op (constraint 5 of the fallback design).
- **Unboxed:** `h.r = { s: n, k: 1 }` retains the whole tuple where it is stored into the field (a
  `ts.Retain` of the record value, which counts each field). `n`'s own release follows. The field's
  record then holds the only count of `n`.

So rc's operations for a record are whole. Own takes two of them away: the box's whole-tuple retain,
for the borrowed fields (spec 32: inference erases it and the release routine skips those fields), and every count of an unboxed record
(spec 36). Under own the record's fields are borrows, not owners.

## Proposal: a refused record becomes rc's record at its site

When the real run still refuses a record, and the record is made in this function (shapes A, B and C),
the fallback gives it back rc's form, for that record only:

1. **Boxed (A, C).** The literal's box becomes an *owning* box:
   - Its borrowed-field mark is removed from the box and from every interface made of it (the
     `ts.NewInterface`, casts and merges `walkRecord` already follows).
   - Its descriptor is the ordinary one, so its release releases every field.
   - The whole-tuple retain at the store into the box is kept, counted (`__own_counted`): it gives
     the box its count of each field, the borrowed ones and the fresh ones alike.
   - This is local to the record: the release reads the value's tag ("the release travels with the
     value", spec 32). So an owning record and a borrowing one, made at two sites, may still meet in
     one local, and each is released by its own routine.
   - A written field (C) then releases what the record owns, as rc's does.
2. **Unboxed (B, C).** The record keeps rc's counts: its retains where it is copied or stored (the
   whole-record `ts.Retain`), and the releases of every local and merge that holds it.
   - `dropUnboxedRecordCounts` skips it, and so does `checkOwnershipOps`' "copies are free".
   - A local or merge that holds it beside an unboxed record that is *not* counted stays an error.
     An unboxed record has no tag, so one release cannot serve both. (This is the rule spec 36 has
     today for an unboxed record meeting an owning value.)
   - This group is the record's own: `countedGroup` gets a record member, the values
     `unboxedRecordFlow` reaches from the literal.
3. **A record from another function (D), and a record returned (A').** These stay errors in this
   step. The record facts (`__own_result_record`, `__own_result_record_unboxed`) are decided by the
   signature pass, for every caller, before inference runs. A caller may be built without the flag.
   This is the plan's "signature-pass errors" family, which first needs a way for the signature pass
   to hand a refusal to inference. That way belongs to that family's own task.
4. **The warning** is the fallback's: `-mm=own counts this record here (--own-fallback=count): it
   borrows 'X', and is stored, returned or captured past it`. The record's report is its note, as
   for any counted value.

What does not change:
- Plain own decides as today.
- A record own accepts is never counted (rule 2 of "Adding a family").
- A string field is still copied (spec 22), never counted.
- Stack promotion still refuses a boxed record that has a borrowed field. An owning one is an
  ordinary box again.

## Where it goes

- **Inference** (`OwnershipInferenceRecords.cpp`): `checkBorrowingRecords` and `checkRecordResults`
  run with no subject (no `SubjectScope`), outside `refusingByDesign`. So their reports are tied to no
  value, and the handler leaves them as errors. The first change is to arm them with the record's
  value: its box for A and C, the tuple value for B.
- **The repair**, between the dry run and the real run: `countRefusedRecords`. For each refused
  record made here, either the box's marks are dropped and the borrowed fields' retains kept (boxed),
  or the tuple's flow is added to `fn.countedValues`, and `dropUnboxedRecordCounts` and
  `decideRetains` honour that set (unboxed).
- **Lowering:** no change for boxed records. The record release is picked from the op's
  `__own_record_borrowed_fields` (`LowerToLLVM.cpp`, the descriptor for a `ts.NewInterface`), and the
  repair removes it. Unboxed records lower their kept `ts.Retain`/`ts.Release` as rc does.

## Risks, and how each is checked

- **A record made at two sites meeting in one local** (boxed: allowed, per-value tag; unboxed:
  refused). A test of each, looped.
- **A borrowed field read back out of a counted record** and stored elsewhere (`const s = r.start;
  keep(s)`): rc retains for that store. It is in the record's group only if `walkRecord` reaches
  it. Test: the read kept after the record's owner is released.
- **The function with a `try`:** as every repair that keeps a retain the record's releases give
  back, refused until unwind legs give counts back. A test pins it as an error.
- **A held read stored into a borrowing literal** (rule 3 of "Adding a family", `intoBorrowedField` in
  `holdReadUntilExit`, the `fallback_held_read_*` tests). A counted record is no longer a borrowing
  one: its field takes its count from the record's retain, and a hold takes its own, each given back
  by its own owner. Whether `fallback_held_read_literal` then compiles is checked, not assumed. It
  stays an error unless its proof passes.
- **A counted unboxed record given to a callee** built without the flag: the callee sees a
  borrowing record and gives no count back; the caller's release still does. A two-module test
  checks it.
- **Proof per "Adding a family", rule 5**, on each record test that compiles:
  - it prints what gc prints;
  - it is looped 30000 times with a 2000-element array per object, and its peak private memory is
    the same as rc's;
  - `mm_fuzz --own-fallback` in plain, `--classes` and `--deep` modes finds nothing;
  - plain own's diagnostics and LLVM IR are unchanged for every own test and corpus file, compared
    with an exact main build.

## Expected result

Shapes A, B and C: 7 of the 14 record tests (A: 1, B: 4, C: 2). The 6 `fallback_held_read_*` tests and the closure,
`Shared<T>` and `@weak` refusals are unrelated and stay as they are. Shapes A' and D (6 tests) wait for
the signature-pass family.

## As built (2026-12-11)

Two points differ from the proposal above, both found while building it:

- **Boxed: a retain per borrowed field, not the whole-tuple retain.** The whole-tuple retain also counts
  the record's fresh fields, which own moves into the box with no release of their own, so keeping it
  leaked each fresh field once. Instead, the real run decides the record as plain own does, with its
  reports tied to the box (`checkBorrowingRecords`' subject), so they become notes of the warning.
  After the real run, `ownCountedRecords` makes three changes:
  - It adds a counted `ts.Retain` of each borrowed field's value right before its store into the literal.
  - It removes `__own_record_borrowed_fields` from the box and the interfaces made of it.
  - It points each interface back at the object literal's ordinary vtable (`useOrdinaryVTable`), in place
    of the copy whose tag names the routine that skips borrowed fields. The box's release then releases
    every field.
- **Unboxed: `UnboxedFlow::Counted`.** A value whose flow reaches only counted records' locals, through
  casts and optionals (`h.r = { s: n, k: 1 }` into a `Rec | null` field), keeps rc's retains and releases:
  `dropUnboxedRecordCounts` and `decideRetains` leave them. Its retains are marked counted. A counted
  record meeting an uncounted one, or an owning value, is `Mixed`, an error as before.

**Not covered:** a record captured by a closure (`value_record_captured`) stays an error, because its
local is a captured cell, which is the closure family's.

**Result:** 10 programs the flag refused now compile with its warning, each printing what gc prints:
- the 9 `own_err` tests `borrowing_record_cell`, `_field_written`, `_kept_arg`, `_kept_param`,
  `_let_outlives`, `record_field_overwritten`, `record_literal_let_field`, `value_record_field_stored`
  and `value_record_global`, now in `fallback_general_test`;
- the corpus file `00const_object_literal_field`.

Looped 30000 times with 2000-element objects, each shape peaks at rc's memory (44-46 MB). Plain own's
diagnostics and LLVM IR are unchanged for all 2,255 own test and corpus files. With the flag, only those
10 files' IR changes.

## Questions for the ruling

1. **Is a refused record counted as rc's record** (its fields owned, a warning at the record), rather
   than staying an error? This changes what a record is under the flag only. Plain own's records
   stay borrowing records.
2. **Unboxed records too** (step 2), or boxed records first and unboxed records in a second change?
   Unboxed records need the larger change: `dropUnboxedRecordCounts` and `decideRetains` learn a
   counted set, and a counted record meeting an uncounted one is refused. After the object-literal
   change, only `@value` types and named tuples are unboxed, so step 2 covers fewer programs than
   today.
3. **Records returned or from another function (A', D) out of scope here**, left to the
   signature-pass family?
