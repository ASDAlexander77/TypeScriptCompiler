# `-mm=own`: readiness

Where the single-owner memory model stands, measured on `main` at `363b13ce`, 2026-11-15, with the
Release compiler on Windows x64. The linked-list rows of [Shapes that matter](#shapes-that-matter)
were rejected in that measurement and are fixed by the change that adds this page; the table shows
them as they are with it. The figures were taken again on 2026-12-10 at `e8210c74`
([Measured on 2026-12-10](#measured-on-2026-12-10)); the lines below that they change say so. The
model itself is described in
[own-memory-model.md](own-memory-model.md); the tiers and their exit criteria are in the
[production-readiness plan](production-readiness-plan.md).

## Verdict

**`-mm=own` is not ready for production. It is usable for new code written for it, and it is a
preview for porting existing TypeScript.**

- Everything its design set out to build is built, and the tracker has no open defect against it.
- Nothing unsound was found in this round of measurement.
- It still rejects about one in five programs the other models accept (15% on 2026-12-10, 12%
  with `--own-fallback=count`). A back-reference is a
  `WeakRef<T>` (spec 84), which a module that also spawns threads with closures cannot use.
- Memory-safety bugs were still being found in real code in the three days before this was written.
- None of the three tier 3 exit criteria in the plan is met.

It stays in tier 3 ("experimental") in the plan's terms.

## Scorecard

| Area | Status | What it rests on |
| --- | --- | --- |
| Design | Complete | Spec phases 0-8 and the later designs (parameter decorators, facts from object files, immortal keepers, generic containers, `WeakRef<T>`, `@weak` fields) are merged. |
| Tracker | Clean | No open GitHub issue. The own items of `TSLANG_ISSUES.md` (31-33, 39-42, 47-85) are fixed, with one remnant: whole-program facts (item 48). |
| Soundness | No failure found, not proven | See [Soundness](#soundness). |
| Coverage of TypeScript | Partial | 707 of 882 corpus files (80%) compiled; 1082 of 1276 (85%) on 2026-12-10. See [Coverage](#coverage). |
| Default library | Nearly complete | Its `-mm=own` build passes its tests; 2 of 230 are skipped as refused by design (`array_flatMap_shared`, `map_groupBy`). |
| Separate compilation | Works, with a cost | `--own-facts` and shared libraries carry facts. A call of a method of an exported class that is not `@final` still ends every borrow. |
| Platforms | In the release matrix | Windows, Linux, wasm32/wasm64 and Android run the own legs in CI. Only Windows was run for this document. |
| Tests | Broad | 560 files in `tslang/test/tester/own` (359 of them expected errors); 852 files (381 of them expected errors) on 2026-12-10. The general corpus runs under own in CI. |
| Real code | One program | native_ts_graphics compiles and passes 525/525 under own, after a 55-file source change. See [Real code](#real-code). |
| Tier 3 exit criteria | 0 of 3 | See [Exit criteria](#exit-criteria). |

## Soundness

The claim of the model is that an accepted program never frees a block twice, never reads a freed
one and never leaks. What was checked:

- **Differential fuzzing.** `tslang/test/fuzz/mm_fuzz.py`, 400 seeds from 915000: 738 programs
  checked, 353 accepted by own, each built ahead of time and compared with `-mm=gc`. No mismatch,
  no crash, under own or rc.
- **Churn loops.** Four shapes that older notes or the guide called refused, and that compile today
  (a parameter a generator assigns, a value merged from `?:` stored into a field and then used, a
  new object passed through a function that returns its argument, a reassigned `Shared<T>`
  parameter): one to three million iterations each, ahead of time. Output equal to gc's, and peak
  memory flat at 5.7 MB.
- **The corpus.** No file made the compiler crash under own.
- **Linux, under AddressSanitizer (2026-12-11).** `mm_fuzz.py --sanitize` builds the rc and own
  programs with `--sanitize=address`, so a read of freed memory or a double free is reported where it
  happens instead of hoping churn reuses the block. In WSL, 300 seeds in each of the four modes
  (plain, `--classes`, `--deep`, `--own-fallback --deep`): 2,320 programs checked, 1,164 accepted by
  own, no failure. The first run of the weekly workflow (50 seeds a mode): 383 programs checked, 191 accepted by own, no failure, about 21 minutes a mode with the build. A double free
  planted to check the sanitizer is seen was reported under rc and own each time; under
  `MALLOC_PERTURB_` alone the same program hung.

This is weak evidence, for three reasons. Half of what the fuzzer generates is rejected, so only
the half own accepts says anything about own. Until 2026-12-11 it was Windows only, and the Windows
heap hides double frees that glibc reports; the Linux runs are still small.
And compiling one real codebase turned up, between 2026-11-13 and 2026-11-15, a read of freed
memory (item 50), a double free (item 83), a fix that leaked 2.7 GB and was backed out (item 80),
and a compiler crash in about one run in 500 (#867). All are fixed. The rate says more are there:
the change that added this page accepted a walk that cut the list ahead of itself (`const nx =
n.next; n.next = null; n = nx`) and read the freed node, found the same day by a probe written for
the next change (spec 83).

## Coverage

Every file of `tslang/test/tester/tests` was compiled with `--no-default-lib --opt --opt_level=3`
under gc and under own. Of 915 files, 882 compile under gc; of those, 707 compile under own and 175
are rejected. The corpus holds own's own regression tests, which raises the figure, and a few
multi-file tests compiled alone without their facts, which lowers it.

The rejections, by message:

| Count | Message | Kind |
| --- | --- | --- |
| 23 | takes a second reference; cannot prove a move or a borrow here yet | Not yet |
| 19 | borrows a field but is used after it may be released or overwritten | Rule, often conservative |
| 19 | used after its value was moved | Rule |
| 15 | borrows a field and cannot be stored, returned or captured | Rule |
| 9 | an object literal that holds a value it owns is moved only into a local or returned | Not yet |
| 8 | a parameter, kept here, but the callers cannot be made to give it up | Needs `@keeps` |
| 7 | merged from several branches (`?:`, `&&`, `\|\|`, `??`, a loop) | Not yet |
| 7 + 6 | borrows an element (stored, or used after a release) | Rule |
| 6 + 4 | borrows the result of a call | Rule |
| 5 | captured by a closure that escapes, and still used | By design |
| 5 | a global's value lent to a call that may release it | Conservative |
| 42 | 22 other messages, one to five files each | Mixed |

Measured again on 2026-11-16 after spec 86 (values merged by `?:`, constant merges, an optional record's
field read): of 890 files that compile under gc, 724 compile under own; "takes a second reference"
dropped from 24 files to 19 and "merged from several branches" from 7 to 5. No file went the other way.

After spec 88 (a literal that takes a `let`, `?:` of two fresh values, nested and global records,
literals tagged into a union): of 892 files that compile under gc, 728 compile under own; "an object literal that holds a value
it owns" dropped from 9 files to 6 and "takes a second reference" from 19 to 18. No file went the other way.

After spec 89 (a method value takes its object): 729 compile under own; `00bound_method_count` runs.

After spec 90 (a `let` in a `try`, a `switch`'s narrowed parameter, `??=` / `||=` / `&&=` assign only
where needed): 735 compile under own (`logicalAssignment5*`, `03union_type*`, `00try_cleanup_then_catch`).
No file went the other way.

After specs 91-92 (a read-only `view` borrows its elements; a value boxed into `any` only to be cast
back borrows; `<Opaque>x` borrows): 740 compile under own (`00any_types`, `00any_unbox_interface_class`,
`00opaque_nullable_compare`, `00union_global_init`, `00union_member_padding`). No file went the other way.

After spec 94 (a `let` reassigned from other locals borrows each value, a list walked from a local head, a `?:` of `@value` literals holding new objects, one object literal given to interface parameters more than once): 751 of 900 compile under own (`00for_optional_class_condition`, `00interface_object`, `00conditional_nested_record_literal_temporary`). No file went the other way.

After spec 95 (`return` inside `using`, a parameter's `let` after `??=` or `||=`, a `?:` of literals given to an interface or held by a `const`, a kept parameter in a returned literal): 758 of 944 compile under own (`00array7`, `00using_unwind_outer_locals`, and five more from the corpus growing and from other fixes on main: `00generator6`, `00owned_unions`, `00safe_cast_bug`, `00string_union_elements`, `00tslang_issues_92_124`). No file went the other way.

Measured on 2026-11-23 with `--own-fallback=count` (branch `own-rc-fallback` at `69390f91`, a corpus of
1072 files): of 1032 files that compile under gc, 863 compile under own and 882 with the flag, 19 more,
with 42 warnings between them. No file compiles under own and not with the flag. The 150 still refused are
mostly the shapes the flag does not reach: a borrow of a call's result, escaping closures, parameters kept
or assigned, object literals, `any` element access, globals. The fuzzer with the flag first found 9 programs that stop with an access violation under own with the flag
and run under rc and gc, 7 that leak, and 1 that fails in lowering. After the fixes of 2026-11-23:

- A `let` that borrows a field or an element and is then given a new value, which own repairs (its new
  values go into a holder), is repaired with the flag too, not counted: that was 8 of the 9 crashes, and
  the 5 warnings in `00for_optional_class_condition` and `00tslang_issue_66` are gone. No corpus file own
  accepts gets a count with the flag.
- Three shapes whose rc operations cannot be kept whole stay errors with the flag: a value put into a
  field of an object literal (rc counts it with a retain of the whole literal), a store whose release of
  the field's old value another value's decision took (`p.v = p.v; p.v = p.v`), and a captured `const`
  given a counted value in a loop (was the lowering failure, now own's error at its place).
- The 7 leaks are not the flag's: five of them (043, 152, 184, 290, 304) leak the same under own without
  the flag once their counted lines are removed, and all seven are flat with the flag once one shape is
  replaced - an array literal no local holds,
  indexed (`[a, b][1]`) or given to a call (`f([mk(1)])`). That was an own leak, with or without the
  flag (v0.0-pre-alpha134 too), and it is fixed (own-literal-temp-leak): such a literal is given back at
  the end of its block, or after the call, with what it owns, and all seven are flat with the flag as they
  are. A string element a `let` is given is a copy; an object element stays a borrow (see
  own-memory-model.md, Strings). The shapes that still leaked after that are freed too
  (own-literal-temp-leak, Task 9): a literal nested in another (`[[mk(i)], [mk(2)]][0][0]`), one given a
  local's or a counted object besides new ones (`f([mk(i), o])`, fuzz 1123352 with the flag), and one whose
  element a `?:` branch yields (`c ? [mk(i)][0] : null`, held past the conditional).

The re-runs found two more and they are fixed too: a local declared from a counted local (`const n16 =
n15`) is counted with it, and a string a keeping call is given its copy for is not counted (own
accepts that program).

Now (`mm_fuzz.py --jobs 4 run --own-fallback --count 400`, seeds 1122000, 1123000, 1124000, 1125000 and
1126000): 689 to 699 programs checked per seed, 366 to 381 accepted by own with the flag, no failure.
The programs own accepts only with the flag (`--own-fallback leaks --avoid literal-temp --flag-only`),
against rc and gc: 55, 58, 67, 73 and 65 on those seeds, none growing beyond rc. Without `--avoid`, after
the literal fix: 58 on seed 1122000, none growing (7 leaked before it), and 62 on seed 1123000, one
growing (1123352, +44.5 MB, +87.5 before): a literal no local holds that holds a new object and a counted
one (`f([mk(i), GA[0]])`), which is still not given back; the same literal in a local is. On the same seeds, no generated program own accepts without
the flag is refused or counted with it. The corpus: 882 with the flag, as before; no file lost, and no
file own accepts gets a count. On a heap that faults at a use after free or a double free (every
block on its own pages, freed pages never reused; 2026-11-23): the 35 programs of the flag's run
tests and the share and thread tests, and the 28 programs of 200 generated ones that the flag
counts, each built ahead of time at -O0 and -O3, all ran without a fault and printed what gc
prints. Windows only: the Linux legs run on CI, where glibc reports double frees the Windows heap
hides.

### Measured on 2026-12-10

`main` at `e8210c74`, Release, Windows x64, the same options as the first sweep, compile only.

| Measure | 2026-12-10 | Before |
| --- | --- | --- |
| Corpus files own compiles, of those gc compiles | 1082 of 1276 (84.8%) | 863 of 1032 (83.6%) on 2026-11-23 |
| The same with `--own-fallback=count` | 1117 of 1276 (87.5%), 124 warnings in 55 files | 882 of 1032 (85.5%) |
| `own_err_*` tests that compile with the flag | 132 of 363 | 78, then 116, on 2026-12-09 |
| Files own compiles and the flag refuses | 0 | 0 |
| Compiler crashes in either sweep | 0 | 0 |

Coverage moved by about one point in the 56 changes to own between 2026-11-25 and this
measurement, and the corpus grew in that time with the tests those changes added. Of the 56, 15
name a crash, a read of freed memory, a block freed twice, a leak or a wrong result in their
titles; the latest are from 2026-12-09 and 2026-12-10.

The 194 refusals have 58 different first messages. The most frequent:

| Count | Message |
| --- | --- |
| 25 | used after its value was moved |
| 13 | a value that borrows a place is used after it may be released or overwritten |
| 12 | a value that borrows a place cannot be stored, returned or captured |
| 9 | element access of an `any` is not supported under own |
| 7 | a parameter, kept here, but the callers cannot be made to give it up |
| 7 | captured by a closure that escapes, and still used |
| 7 + 4 | takes a second reference; cannot prove a move or a borrow here yet |
| 6 | a value that borrows a field cannot be stored, returned or captured |
| 5 | moved inside a loop but made outside it |
| 5 | borrows its generator's arguments |

With the flag, "used after its value was moved" drops to 15 files and the two "borrows a place"
messages to 3 each; kept parameters, `any` element access, escaping closures and "cannot
prove yet" stay as they are.

The fuzzer, two ranges of 120 seeds: plain from 1210000, 222 programs checked, 113 accepted by own;
`--own-fallback --deep` from 1211000, 233 checked, 113 accepted. No failure in either. The flag
still refuses about half of what the fuzzer generates.

Ten everyday shapes, written as they would be for Node and run under the JIT with the default
library:

| Shape | own | With the flag |
| --- | --- | --- |
| A handler list with `on`, `off` and `emit`, the handler kept in a local too | Refused: the handler is used after it moved, and its captured variable is read | Refused |
| `new Map<string, User>()` | Refused by design; `Shared<User>` | Refused |
| `items.filter(...)` over class instances | Refused by design; `Shared<Item>` | Refused |
| `this.selected = this.items.find(...) ?? null` | Refused: a borrow stored | No longer reported; not run on its own |
| `let best = a[0]; for (...) best = s; return best` | Refused: a borrow returned | Refused |
| A swap through a local, of elements and of two `let`s | Refused | Runs, 2 warnings |
| An object given to a constructor's array and to another array, then pushed to a queue | Refused | Runs, 2 warnings |
| A tree with `parent` and `children` | Refused: an ownership cycle; runs with `@weak parent` | Runs (the cycle is never freed) |
| A global replaced, its old value pushed to a global array | Refused: the value cannot be made immortal there | Refused |
| `await work(j)` in a `for (const j of jobs)` | Refused: `j` borrows an element | Runs, 1 warning |

A single run of each says whether it compiles, not that it is sound.

About 50 of the 175 say in the message that the compiler cannot prove something yet. The rest are
the model's rules; some of those are the single-owner design working as intended, and some are the
analysis being more careful than the program needs.

### Shapes that matter

Probed one by one under the JIT:

| Shape | Result |
| --- | --- |
| Walking a list: `for (let c = this.head; c; c = c.next)` | Compiles and runs |
| Walking a list from a local head: `let node = head; while (node) node = node.next` | Compiles and runs (spec 94); giving the head up or cutting the list during the walk is rejected |
| Reassigning a `let` from other locals: `let b = q; ... b = r` | Compiles and runs (spec 94): it borrows each |
| `return s` inside a `using` block | Compiles and runs (spec 95), also when dispose or the constructor throws |
| A literal holding a kept parameter, returned: `return { k }` | Compiles and runs (spec 95); not from an exported function, whose parameters are not kept |
| A `?:` of literals holding new objects, as an interface or in a `const` | Compiles and runs (spec 95) |
| List `push`: `n.next = this.head; this.head = n` | Compiles and runs |
| Appending at the tail, cutting the tail: `c.next = n`, `c.next = null` after the walk | Compiles and runs |
| List `pop`: `this.head = this.head.next`; unlinking: `c.next = c.next.next` | Compiles and runs |
| Using the popped node afterwards: `this.head = h.next; return h.v` | Rejected: the node is freed by the assignment; read it first |
| Push through a constructor: `this.head = new Node(v, this.head)` | Compiles and runs, when the constructor is in the same module and never throws |
| Walking by assigning a parameter: `n = n.next` | Compiles and runs |
| Tree insert by recursion on a parameter: `t.l = ins(t.l, v)` | Compiles and runs, when the function is in the same module and never throws |
| Cutting while walking: `const nx = n.next; n.next = null; n = nx` | Rejected: the cut frees what `nx` names (accepted by mistake from 2026-11-16 until spec 83) |
| Tree insert and sum as methods recursing on `this` | Compiles and runs |
| Parent link: `k.parent = new WeakRef(this)` | Compiles and runs (spec 84); `deref()` gives `undefined` once the parent is freed |
| `new WeakRef(a)` | Compiles and runs under own, gc and none; rc refuses it |
| Parent link as a field: `@weak parent: Node \| null`, `c.parent = this`, `this.parent.v` | Compiles and runs (spec 93); a read after the parent was freed stops the program |
| `new Map<string, Node>()`, `filter` over class instances | Rejected by design; `Shared<Node>` |
| Swap through a local: `let t = a[i]; a[i] = a[j]; a[j] = t` | Rejected by design; `[a[i], a[j]] = [a[j], a[i]]` |
| `x ??= new B()` on a parameter, a local or a field | Compiles and runs (spec 90): a plain assignment where `x` is null; `??=` of an accessor is still rejected |
| `let t = p` inside `try`, `switch (s.kind)` over a union parameter | Compiles and runs (spec 90): borrows, as outside `try` and under `if` |
| `const w = a.view(0, 1)` only read | Compiles and runs (spec 91): borrows the elements; a call or `pop` before a read of it is rejected |
| `(<T><any>s).f`, `const box = a as any; (box as T[]).push(x)` | Compiles and runs (spec 92): the box borrows |
| `<Opaque>x` of a local or a field; `<Opaque>new Item()` | Compiles and runs: borrows (spec 92); a temporary is rejected - keep it in a variable first |
| `return set ? n : undefined`, `h.n = set ? n : null` of an owned local | Compiles and runs: `n` moves on the way that chooses it, and is released on the other |
| `return first ? shared : other` of globals never reassigned, `c ? 1 : "one"` | Compiles and runs: the merge owns nothing |
| `let p: Node \| null = on() ? mk(3) : null` at the top level | Compiles and runs |
| `return set ? n : m` of two owned locals | Compiles and runs (spec 88): both move into what is selected, and the other is released there |
| `return { s, n }`, `const o = { s, node }; return o` with `let`s | Compiles and runs (spec 88): the record takes them |
| Method values: `h.f = v.get`, `return v.get`, `let f = v.get` | Compiles and runs (spec 89): stored or returned it takes `v`; kept beside `v` it borrows |
| A method read through an interface, stored or returned (`return o.fn`) | Rejected, with what to do instead; `--own-fallback=count` counts it as `-mm=rc` does |
| A closure that assigns a parameter it captures | Rejected |
| `m.forEach((v, k) => { total += v; })` on a `Map` or a `Set` | Compiles and runs |
| `m.forEach((v, k) => { names.push(k); })` | Compiles and runs: a callback declaring fewer parameters than `forEach` passes is given a copy of a string it keeps |
| try/catch/finally, unions, `any`, async functions (11 corpus files) | Compile; async was not run for this document |

## Real code

native_ts_graphics (the `build-own` of powder_sandbox) is the one outside codebase compiled under
own. The sweep that got it there produced compiler items 50-85 in three days, and the source needed
a 55-file change (+432 / -351): getters that return an object of the caller's own instead of a lent
one, statements reordered so a value is used before it is given away, global rows copied where
kept, `@final` on classes, and swaps in place of a sort through a temporary. With those it passes
its 525 tests under own, as under gc and rc.

That is the realistic cost of a port today: the program works, and a noticeable share of it is
rewritten to say who owns what.

On 2026-11-23 the source from before the port (`9d3aa31`, with only the later MSVC build fix for NRI)
was built under own with `--own-fallback=count`. It does not build fully: of 252 TypeScript modules, 14
are refused and 113 are not reached because a module they import is refused. The NRI examples all stop
at two core modules whose exported methods keep parameters (`@keeps`, which the flag does not cover).
What builds passes: 250 of the 525 tests run and all 250 pass (236 without the flag), with 62 places
counted. Three of those places were the shape the fuzzer found crashing (in `core/donut_first_person_camera.ts`
and `examples/sakura_forest_ser.ts`); no test that runs them failed. That shape is no longer counted
(since 2026-11-23); the native_ts_graphics figures have not been measured again. The other refusals are kept parameters, borrows of fields stored or used after a release that
the flag still refuses, and one type error the newer compiler reports in the old source.

## Performance

Covered in [performance.md](performance.md) and [memory-models.md](memory-models.md). In short: the
ray tracer under own runs within about 1.4x of the Rust version with `@value` vectors, memory stays
at the working set, and there is no collector or count at run time. Performance is not what holds
the model back.

## Exit criteria

From the plan's Phase 5 row for `-mm=own`:

| Criterion | Met | Notes |
| --- | --- | --- |
| Close the open items: optional accessor fields, capturing callbacks | Half | An optional interface field filled by an accessor is a clean error under every model, not supported. Capturing callbacks over `Map` and `Set` work, keys and values pushed into a captured array included; an error found in such a callback points at its source. |
| A written specification of the ownership rules | No | The rules exist as a design log of about 5,000 lines (`tslang/docs/superpowers/specs/2026-09-24-own-memory-model-design.md`) and as the user guide. Neither is a specification someone could implement or check against. |
| Error messages reviewed by someone new to the model | No | Not done. Messages name the variable with or without `--di` (`'item' is used here after its value was moved`, `'v' borrows 'r.value'`). A value no variable holds - a temporary, a call's argument read from a field - is described by what it borrows (`a value that borrows 'p.n' is used here after it may be released or overwritten`); no corpus message says `'this value'` any more. |

The tier also repeats the Phase 2 gate for its own scope: no open crash or miscompile, an
assertions-enabled CI leg, and a soak run. The first holds today; the other two do not exist for own.

## What is left, in order

1. **Back-references beyond WeakRef.** `WeakRef<T>` works (spec 84): the target's header word holds
   the weak count, and a freed target is a tombstone until its last WeakRef goes. A `@weak` field reads
   it as a plain field, checked on every read (spec 93). Left: a module that makes WeakRefs cannot spawn
   threads with closures, and dropping the check where the compiler can prove the parent alive.
2. **The rest of linked structures.** A list, a node built from the old head, a walk that assigns a
   parameter and the recursive tree insert work (spec 83). A call that may throw, or one into another
   module, still cannot take a field this way, and the popped node cannot be used after the assignment that frees it.
3. **The "not yet" messages.** Second references the compiler cannot classify, values merged from
   branches, object literals that hold owned values.
4. **Whole-program facts**, so a class nobody extends does not need `@final` to keep its callers'
   borrows. Built for `--emit=exe` of a program whose modules the compiler builds itself
   (2026-12-10); left for the JIT, whose cache would have to rebuild a base's module when a new
   subclass appears.
5. **The exit criteria**: a rules specification and an outside review of the messages. Variable names
   no longer need `--di`, and a value no variable holds is described by what it borrows.
6. **Soundness evidence at scale**: a second and third outside codebase, and the weekly runs' figures.
   Fuzzing on Linux is a routine run since 2026-12-11: `.github/workflows/fuzz-own-linux.yml` runs
   `mm_fuzz.py --sanitize` every Monday, own and rc built under AddressSanitizer, 300 programs in each
   of four modes (see [Soundness](#soundness)); what to do with a red run is in the header of
   `tslang/test/fuzz/mm_fuzz.py`, "The weekly run". It is not a check a pull request needs. The first
   three scheduled runs' figures go here when they are in.

A draft of the rules is in [own-rules.md](own-rules.md) (item 5; a draft, so the exit criterion is
still not met). Plans of 2026-12-10 for items 4 and 6, for the counted fallback, and for making the
model's costs visible, are in `docs/superpowers/plans` (`2026-12-10-own-*.md`). None of them is for
item 3.

## What it is ready for

| Use | Ready |
| --- | --- |
| New code written for own: trees of owners, values, arrays, strings, `Shared<T>` where shared | Yes, as a preview |
| Numeric and allocation-heavy kernels where a collector or counting costs too much | Yes, as a preview |
| Porting an existing TypeScript program unchanged | No |
| Programs built on graphs with back-references | As a preview, with `WeakRef<T>`; not with threads in the same module |
| A release that promises memory safety to outside users | No |

## How this was measured

- Compiler: `main` at `363b13ce`, Release, Windows 11 x64. Default library built the same day.
- Corpus sweep: each file of `tslang/test/tester/tests` with `--emit=llvm --no-default-lib --opt
  --opt_level=3`, under `-mm=gc` and `-mm=own`, compile only.
- Fuzzer: `python mm_fuzz.py --jobs 4 run --count 400 --seed 915000`.
- Probes and churn loops: small files, JIT for accept or reject, ahead-of-time builds for output and
  peak working set against gc.
- 2026-12-10: the same sweep with the output discarded, over `tslang/test/tester/tests` under gc,
  own and own with `--own-fallback=count`, and over `tslang/test/tester/own/own_err_*.ts` with the
  flag; `mm_fuzz.py --jobs 4 run --count 120 --seed 1210000` and `mm_fuzz.py --jobs 4
  --own-fallback --deep run --count 120 --seed 1211000`; the ten shapes with `--emit=jit` and the
  default library. Nothing of 2026-11-15's other measurements was taken again.
- 2026-12-11: `mm_fuzz.py --jobs 4 --sanitize [mode] run --count 300` in WSL (Ubuntu, LLVM 23.1.6,
  the compiler of `fc23704e`), seeds 1311000 (plain), 1312000 (`--classes`), 1313000 (`--deep`),
  1314000 (`--own-fallback --deep`); the first run of `fuzz-own-linux.yml`, 50 seeds a mode from 1000.
- Not run: the full ctest suite, the default library's tests, anything else on Linux, wasm or Android.
  Those lines of the scorecard come from the CI configuration and the repository's records.
