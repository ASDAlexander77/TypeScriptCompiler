# `-mm=own`: the ownership rules

**Status: draft.** Written on 2026-12-10 from the compiler at `e8210c74`: the user guide
([own-memory-model.md](own-memory-model.md)), the order of the steps in
`OwnershipInferencePass::analyze` and the driver in `OwnershipInferencePass::runOnFunction`
(`tslang/lib/TypeScript/OwnershipInferencePass.cpp`), and the list of expected errors in
`tslang/test/tester/CMakeLists.txt` (`own_error_cases`). It has not been checked rule by rule
against the code, and it is not yet the specification the readiness page asks for
([own-readiness.md](own-readiness.md), exit criteria). A rule marked *(to verify)* is stated from
the guide alone.

The guide teaches the model by example. This page states it as rules: what the terms mean, what
the compiler decides for each second reference, in which order, and what each error means. Where
the two disagree, the compiler is right and this page is wrong.

- [Terms](#terms)
- [The invariant](#the-invariant)
- [The three base rules](#the-three-base-rules)
- [What ends a borrow](#what-ends-a-borrow)
- [The decision order](#the-decision-order)
- [The boundary of decision 5](#the-boundary-of-decision-5)
- [Conditions that switch a rule off](#conditions-that-switch-a-rule-off)
- [Facts about functions](#facts-about-functions)
- [What runs at run time](#what-runs-at-run-time)
- [The errors](#the-errors)
- [Open questions](#open-questions)

## Terms

| Term | Meaning |
| --- | --- |
| Block | One heap allocation: an object, an array's header and data, a string, a closure's box, a captured variable's cell, an `any` box. |
| Value type | A type with no block: a number, a boolean, an enum, a `@value` class or interface, a string literal (constant data). It needs no owner. |
| Place | Something that can hold a reference: a local, a parameter, a field, an array element, a global, a captured variable's cell. |
| Owner | The one place responsible for freeing a block. |
| Fresh value | A value no place holds yet: a `new`, a literal, the result of a call that returns an owned value. |
| Move | The owner changes. The source place may not be read afterwards. Nothing happens at run time. |
| Borrow | A reference that owns nothing. It is valid until one of the events in [What ends a borrow](#what-ends-a-borrow). |
| Root | The place a borrow was read from, followed back through field and element reads: a local, a parameter, `this` or a global. |
| Unit | A value together with the values derived from it by a cast, a view (an interface, a union, an optional) or a `?:`. One decision is made per unit. |
| Counted | A block with more than one owner, tracked by a count in its header word. |
| Immortal | A block that is never freed: constant data, and what a keeper holds. |
| Keeper | A module-level array that is only ever pushed onto. |

## The invariant

In a program the compiler accepts, at every point of every run:

1. Each block that is not immortal has exactly one owner, plus the extra owners its header word
   counts.
2. A block is freed when its last owner gives it up, and only then.
3. No borrow is read after the block it names was freed.

Cycles are the one exception to "freed": a cycle through counted blocks, `Shared<T>` handles or
immortal blocks is never freed. Under plain own a cycle through single owners is a compile error.

## The three base rules

1. **Arguments are borrowed.** A call lends its arguments. The callee may not keep one unless its
   facts say it does (see [Facts about functions](#facts-about-functions)); then the caller moves
   the argument in.
2. **Results are owned.** The caller owns what a call returns, unless the callee's facts say the
   result is a borrow of an argument.
3. **Containers own.** A store into a field, an element or a global moves the value in. A read out
   of one is a borrow whose root is the container's root.

An owner gives its block up when its scope ends, when it is overwritten, when it is `delete`d, or
when the block is removed from its container (`pop`, `shift`, `splice`).

## What ends a borrow

A borrow read from place `P` with root `R` ends at the first of:

1. A write to `P`, or to any place on the path from `R` to `P`.
2. A removal from the container that holds `P`.
3. The end of `R`: its scope ends, it is assigned, moved, or assigned by a closure.
4. A call that may do 1 to 3. A call may do so unless its facts say it frees nothing, or name the
   fields it frees and `P` is not among them. A call of a function the compiler knows nothing about
   may free anything.
5. For a borrow of a `WeakRef`'s or a `@weak` field's target: anything that may free an object of
   the target's type.

A `readonly` field, or a `private` field nothing writes after the constructor, is not written by any
call, so events 1 and 4 do not apply to it; event 3 still does.

A borrow may be read, passed as an argument, and copied into another borrowing local. It may not be
stored into a place that outlives it, returned, or captured by a closure that escapes.

## The decision order

For each place where a block would get a second reference, the compiler takes the first of these
that applies. The order is the order of `runOnFunction`: a first analysis as written (the dry run),
the repairs for what it refused, and the analysis again.

| # | Decision | Applies when | Run-time cost |
| --- | --- | --- | --- |
| 1 | **Not a block** | The value is a value type or constant data. | None |
| 2 | **Move** | Nothing reads the source after the taker, on any path; the taker is not on a loop the value was made outside of; every release of the source the taker reaches is dominated by it. | None |
| 3 | **Borrow** | The new reference is a local, an argument or a closure that does not escape, and no event that ends the borrow is followed by a use of it. | None |
| 4 | **Copy** | The value is a string or an `any` that can be copied there, and neither 2 nor 3 applies. | An allocation and a copy |
| 5 | **Count, with a warning** | The reference is a local that borrows and is used after an event of kind 2 or 4 above (a call that may free it, a `pop`, an overwrite before the use), or a `let` given several values, or a local holding a global's value. | A count up and down |
| 6 | *(removed 2026-12-10)* | The deferred release. A field given a fresh value by this function, at most once, while a local still borrows the old one is now decision 5: the local is counted, with a warning. | |
| 7 | **Immortal** | The value is pushed into a keeper. | None; the block is never freed |
| 8 | **Count, with a warning** | `--own-fallback=count` is given and one of the errors it covers would be reported. | A count up and down |
| 9 | **Error** | None of the above. | |

Decision 5 prints `-mm=own counts this object here: ...` at the borrow, with notes at the call or
overwrite and at the use after it (USER RULING 2026-12-10); `--nowarn` hides it. A borrow used after
this function overwrites, at most once and with a fresh value, the field it borrows from (what
decision 6 covered until 2026-12-10) is counted the way decision 8 counts, for that value only and
without the flag: plain own runs such a function again with decision 8's per-value count
(`overwriteCounts`), and any other error in it stays an error. Decisions 4, 5 and 8 are made only in a function the first analysis refused. A function the
first analysis accepts is built from decisions 1 to 3 alone. Decision 7 is made for the module,
before any function is analysed (`OwnershipSignaturePass`).

Three more mechanisms are chosen by the program, not by the compiler: `Shared<T>` (a counted handle),
`WeakRef<T>` and `@weak` (a reference that owns nothing and is checked when read).

## The boundary of decision 5

Decision 5 is made only where the first analysis refused the function. It counts a borrow in
these cases, read from the repairs that make it (`countLetsUsedAfterCalls`, `markMergeShares`,
`countUninitializedLets`, and the overwrite count of `overwriteCounts`):

- **Used after an event that may end it.** A local (or a `const` the compiler folded into its
  read) given a read of a place - a field, an element, a global, a call's lent result - and used
  after a call that may free what it reads, after this function frees it itself (`pop`, an
  element or field written), or after the global is given a new value. A string or an `any` is
  copied instead (decision 4). A local assigned again is counted with every value it is given.
- **Used after this function overwrites its field once.** The borrow's root field is given a fresh
  value (`null`, a literal, `new`), the assignment runs at most once (not in a loop), and the
  function has one exit and no `try`.
- **Merged with a value that owns.** `c ? e : new B()` of a borrow `e`: the merge takes a share of
  `e`.
- **A `let` declared without a value**, given a borrow later.

In every case the count is refused, and the error stays, for a value whose block a count cannot
carry: a captured variable's cell, a `Shared<T>` handle, a tagged union's payload, a closure, an
object that may have a field of one of those, and a value made from a literal. These are a list
of shapes, not one property of the borrow: the property they share is "a local that borrows and
whose owner may let go before its last use", but which events are seen depends on the analysis
that reports them (a place read, a global read, a merge). That list is the next thing to simplify
(open question 1).

## Conditions that switch a rule off

| Condition | Effect |
| --- | --- |
| The function has a `try` whose body may throw | A borrow used after an overwrite of its field is an error. Decision 8 does not hold a borrow used after its owner let go. *(to verify: which parts of decision 5)* |
| The assignment or the taker is inside a loop | A borrow used after an overwrite of its field is an error. A move of a value made outside the loop is an error. |
| The value is merged from a fresh value and a borrow (`c ? first : new Item(1)`) | Error: the result would own on one path and borrow on the other. |
| The callee is in another module, or is a method of an exported class that is not `@final` | Its call may free anything, unless `--own-facts` or a decorator says otherwise. |
| The object may have a field held through a type descriptor (a tagged union, a closure) | Decision 8 does not count it. |

## Facts about functions

Inside one module the compiler infers these for every function whose callers it can all see, and
pins them on each call it resolves. For a function another module can call, they come from its
signature.

| Fact | Decorator | Meaning for the caller |
| --- | --- | --- |
| Keeps parameter `p` | `@keeps("p")` | The argument moves in. |
| Result borrows `p` | `@lends("p")` | The result is a borrow with `p`'s root. |
| Result is a record borrowing `p`, `q` | `@lends("p", "q") @record` | The caller owns the record; its fields are borrows. |
| A generator's state borrows `p` | `@borrows("p")` | The generator may not outlive `p`. |
| A returned object reads `p` by an address it does not own | `@borrows("p")` | The caller owns the object, which may not outlive `p`. |
| Keeps `p` for good | `@immortalizes("p")` | The caller makes the argument immortal. |
| Frees nothing | `@nodrops` on a declaration | The call ends no borrow. |
| Frees only named fields | none; recorded in the object file | The call ends borrows of those fields only. |
| Result is fresh | none; recorded in the object file | The caller owns the result. |
| Cannot be overridden | `@final` | A call of it is a call of this body. |

A function has the keep and borrow facts only when every call that can reach it is one the compiler
resolved (the closed world). A function another module can call, one used as a value, and a member
of a virtual family another module may add to are open: for them a kept parameter or a borrowed
result must be in the signature, and its absence is an error.

A program is a closed world in two more ways (USER RULING 2026-12-10, plan
`own-whole-program-facts`). Its own module (`--emit=exe`, or the module the JIT runs) is called by
no other: an exported function, method or constructor there whose open form would be an error (a
kept or lent parameter that cannot be copied) has its facts, and its calls are resolved. And a
program built whole by one `--emit=exe` command - every module compiled from source, no import
cycle - knows the classes one of its modules extends from another: a virtual family of any other
class is the members its module defines, as `@final` would say. A module the program imports keeps
its exports open: the program calls them. `__own_no_drops` alone is safe to
lose: a caller that does not know it only ends more borrows.

## What runs at run time

- A release tests the block's header word: 0 means one owner, and the block is freed; all bits set
  means immortal, and nothing happens; anything else is one owner fewer. This test is in every own
  build, with or without `--own-fallback=count`.
- The word is 32 bits. An object with more than 32,767 counted owners beyond its first, or as many
  WeakRefs, at one time is never freed: a leak, not an error.
- A counted reference (decisions 5 and 8, `Shared<T>`) adds one to the word. A block that crossed a
  share point (`Shared.share`, `Thread.spawn` of a closure, a worker's message, a store into an
  `@atomic` class) changes its word atomically.
- A read of a `@weak` field checks that its target is alive and stops the program if it is not.
- A string copy allocates.

`--own-report` names, with a remark, each place of a program where decisions 4 to 7 put one of
these costs or make a value immortal without a warning, and each count of decision 8 beside its
warning ([the guide](own-memory-model.md#code-for-one-memory-model)).

## The errors

Each error is pinned by at least one test: `own_error_cases` in
`tslang/test/tester/CMakeLists.txt` pairs every `tslang/test/tester/own/own_err_*.ts` file with the
message it must give. The families:

| Family | Message | Rule it reports |
| --- | --- | --- |
| Use after move | `'x' is used here after its value was moved` | Decision 2 failed: a read follows the taker. |
| Move on some paths | `'x' is moved here on some paths only` | A release is reached by paths that moved the value and paths that did not, and cannot be placed on the edges between them. |
| Move in a loop | `'x' is moved inside a loop but was made outside it` | The taker runs again without the value being made again. |
| Borrow kept | `... cannot be stored, returned or captured` | A borrow is given to a place that may outlive it. The subject says what it borrows: a field, an element, a call's result, a captured variable, a generator's arguments, the arguments an object was made from, a temporary. |
| Borrow outlived | `... is used here after it may be released or overwritten` | An event that ends the borrow is followed by a use. The note names the event. |
| Borrowed value moved | `'x' borrows it; a borrowed value cannot be moved` | The owner is moved while a borrow of it is live. |
| Mixed ownership | `'x' is moved here, but it is given a value it borrows elsewhere` and `... is merged from several branches` | One place would own on some paths and borrow on others. |
| Not classified | `... takes a second reference; -mm=own cannot prove a move or a borrow here yet` | No rule matched. Each of these is a gap in the compiler, not a rule of the model. |
| Kept parameter | `'p' is a parameter, kept here, but -mm=own cannot make the callers of 'f' give it up` | The function is open and has no `@keeps`. |
| Returned parameter | `'p' is a parameter, returned here, but -mm=own cannot tell the callers of 'f'` | The function is open and has no `@lends`. |
| Assigned parameter | `'p' is a parameter and cannot be assigned under -mm=own yet` | A parameter captured or assigned by a closure, or assigned by a generator. |
| Escaping closure | `'x' is captured by a closure that escapes, and is still used here` | A closure that escapes owns what it captures. |
| Closure cannot own | `a closure that escapes owns what it captures, but -mm=own cannot move ... into it` | The captured variable is the caller's (a parameter's object, an inherited cell). |
| Global | `the initializer of global 'g' reads a value another owner keeps`, `a value read out of the global 'g' is lent to a call that may release or overwrite it` | A global would be a second owner, or a call may replace the global while its value is lent. |
| Keeper | `-mm=own cannot make the value kept in 'g' immortal here` | A value pushed into a keeper is neither made here nor a parameter. |
| Cycle | `ownership cycle: 'x' is moved into ..., inside an object it already owns` | A move would close a cycle of single owners. |
| Container | `'Map' cannot hold 'T'`, `'filter' would give an element of type 'T' a second owner` | A generic container or method would need two owners of an object. By design: use `Shared<T>`. |
| `any` | `element access of a value of type 'any' is not supported under -mm=own`, `reading a class by a string key gives any` | The type hides which block is read. |
| `@weak` and `WeakRef` | `'f' cannot own a new object; it would be freed at once`, and the declaration errors | A weak reference owns nothing. |
| `delete` | `'delete' of a value this function does not own` | Only an owner can be deleted. |
| Signature | `'f' cannot say both '@keeps' and '@lends'` and the other decorator errors | The decorators contradict each other, or the body. |

With `--own-fallback=count`, 132 of the 363 `own_err` tests compile (2026-12-10). Which families
the flag covers is not tabulated here: the fallback plan's first task makes that table.

## Open questions

These are places where the compiler's behaviour is not yet a rule someone could predict from this
page. Each needs either a rule written here or a change in the compiler.

1. Decision 5's boundary is a list of shapes ([The boundary of decision 5](#the-boundary-of-decision-5)),
   not a property of the borrow.
2. *(Closed 2026-12-10: decision 6 is removed; such a borrow is counted.)*
3. "Not classified" errors are not part of the model. The corpus has 11 files that stop at one.
4. The effect of `try` is stated per repair in the code, not as one rule.
5. Whether the dry run's acceptance is stable: a function the first analysis accepts is built from
   decisions 1 to 3, so adding one statement that the analysis refuses can change how unrelated
   values in the same function are decided.

Decided by the user on 2026-12-10: decision 5 prints a warning under plain own, as decision 8 does,
and decision 6 is removed, what it covered counted (both built). Not yet built: in a program's
entry module an exported function is closed, so the kept-parameter and returned-parameter errors
are a library's; `--own-fallback=count` stays a count of the one refused value. This page states
the compiler as it is at `e8210c74` until those are built.

Plans that act on these, all of 2026-12-10, in `docs/superpowers/plans`: `own-report` (say what is
counted, copied or immortal), `own-fewer-strategies` (questions 1 and 2),
`own-structural-fallback` (decision 8, extended family by family), `own-inference-driver` (question 5),
`own-whole-program-facts` (the facts of a program's modules), `own-linux-sanitizer-fuzz` (evidence
for the invariant).
