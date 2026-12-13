# `--own-fallback=count`: method values counted as rc counts them

Status: design, for approval. Date: 2026-12-13.

## Intent

`-mm=own --own-fallback=count` must leave every refusal of `-mm=own` to `-mm=rc`'s counting (USER RULING
2026-12-09, the general rule; see `2026-11-22-own-rc-fallback-design.md`). Method values are the largest group of
refusals the flag still leaves as errors in the corpus and the own tests (about 13 programs). This design makes the
flag count a refused **method value** the way rc counts it, for a method of a **class object** and a method read
through an **interface**.

A *method value* is a method taken as a value instead of called: `const m = v.get`, `h.f = v.get`, `return v.get`,
`call(c.add, ..)`, and through an interface `return o.fn`, `c = ig.get`, `const mt = a.print`.

## Today

- **rc.** A method value is `{ fn, this, tag }`. For a method of a class or object instance, the tag is the object's
  type descriptor (`getBoundObjectTypeTag`, LowerToLLVM.cpp). Read through an interface, the tag is taken from the
  interface's vtable (`INTERFACE_VTABLE_TYPE_SLOT`), so it names whatever object the interface shows. A retain of the
  method value retains the object through the tag, a release releases it. A method value is born with no count of
  its own; only its receivers take one.
- **Plain own.** A class method value is a *view* of its object (`isView`, OwnershipFacts.h, `ThisSymbolRef` /
  `ThisVirtualSymbolRef` of a class): it **is** the object. Stored or returned it moves the object in (USER RULING
  2026-11-16, "move v"); inference marks it `OWN_BOUND_OWNS_OBJECT_ATTR_NAME` and lowering gives it the object's tag,
  so its release frees the object. One that does not escape has a null tag and borrows. A method read through an
  interface is refused where it would be stored or returned (`reportShapeOfSecondReference`: "a method read through
  an interface cannot be stored or returned under -mm=own yet"). Under own, lowering builds an interface method value
  with no tag (the `!isRefCounted()` branch of `InterfaceSymbolRefOpLowering`).
- **Lowering under the flag** can already count a tagged function value: a retain kept by the flag
  (`OWN_COUNTED_ATTR_NAME`) of a `bound_func` is `retainClosureBoxExtraOwner`, which gives `this` an extra owner when
  the tag is non-null (OwnershipRoutineLogic.h). The release goes through the tag's descriptor release routine, which
  takes an extra owner away before it frees (`emitIfLastReference`). With a null tag it counts nothing.
- **Inference under the flag** refuses it: `reachedThroughDescriptor` says `true` for every `BoundFunctionType` /
  `HybridFunctionType`, so `countedGroup` refuses a group with a retain of a method value (its `uncountable` check on
  the retain's type) and any object whose class may hold one (`mayHoldDescriptorField`). The two sides disagree:
  lowering's `canCountRetainOf` returns `true` for bound and hybrid functions.

## Goals

1. With the flag, a refused class method value is counted as rc counts it: it carries the object's tag, rc's
   retains of it are kept as extra owners of the object, and rc's releases give them back.
2. The same for a method read through an interface: the tag comes from the interface's vtable, as under rc, and the
   "cannot be stored or returned" refusal falls back with the flag.
3. Each newly accepted program prints rc's output and is flat in memory when looped (10000, 40000 and, for any shape
   with a throw, 1000000 rounds), against rc.

## Non-goals

- Plain `-mm=own`: unchanged. Its rulings stand (a method value moves its object; an interface method value stored
  or returned is refused).
- Methods read by a computed key (`c[pick(0)]`: "reading a method through a key moves the object") - later.
- Closures (capture boxes), including escaping closures and `own_fallback_value_closure_stays_error` (an object with a
  closure field reached from a counted value). Function values that are not method values (`let cb = callbackfn`
  where `callbackfn` is a parameter or a function, `01union_type`).
- Methods of primitives (`n.toFixed` stored: a compile error by USER RULING 2026-11-27).
- `any` callables, generators, `Symbol.toPrimitive`.

## Anti-goals

- A method value counted without a tag: its retain would count nothing and the object would be freed while the
  method value still runs on it. Every counted method value must carry a non-null tag at run time, or stay refused.
- A double owner: a method value that plain own already makes own its object (`OWN_BOUND_OWNS_OBJECT_ATTR_NAME`)
  must not also keep rc's retain as an extra owner, or the object leaks.
- Changing what rc does - with one exception the user chose (2026-12-13, section 3b): a function-typed interface
  property filled by a class method gets its tag in rc too, which closes a gap where rc counted nothing.

## Approaches

**A. Count the method value as rc does** - chosen by the user (2026-12-13). Under the flag, a refused method value
gets rc's tag (the object's descriptor, or the interface vtable's), rc's retains of it become extra owners of the
object (lowering's `retainClosureBoxExtraOwner`, existing), and rc's releases give them back through the descriptor.
Inference stops treating a method value as uncountable and counts it with its object. Smallest change; matches rc
exactly; most of the work is in inference.

**B. Rewrite a counted method value as a closure** (`(...a) => v.get(...a)`) capturing the object, and count the
capture box. Not chosen: a new IR shape (arity, `this`), and closures bring their own refusals (escaping closures are
refused by design), so some method values would trade one error for another.

## Design (approach A)

### 1. Which function values are countable (inference)

Split "function value" in `reachedThroughDescriptor` (and the checks built on it: `mayHoldDescriptorField`,
`holdsDescriptorField`, `classMayHoldDescriptorField`, `resultHoldsDescriptorField`) into:

- a **method value** - produced by `ts.ThisSymbolRef` / `ts.ThisVirtualSymbolRef` of a class object (the `isView`
  case) or by `ts.InterfaceSymbolRef` of a method (not a field) - which the flag can count; and
- every other `BoundFunctionType` / `HybridFunctionType` value (closures, function fields, parameters), which stays
  uncountable as today.

The type alone cannot tell them apart, so the check that matters is on **values**: in `countedGroup`'s
`refusedRetain` walk, a retain of a `bound_func` value is countable when the value's root is a method value as
above. Type-only checks on fields (`mayHoldDescriptorField`: a class with a function-typed field) stay as they are:
a field's function value may be a closure.

### 2. Counting a class method value

**How the program reaches counting** (builder check, my call). Plain own refuses the class shapes as a use after a
move ("'v' is used here after its value was moved": `h.f = v.get` moves `v` into the method value). Today
`reportUseAfterMove` offers such a refusal to `countRefusedValues` only for a move into a select or an object
literal's field, because a local, field or call the value moved into "keeps none of rc's ops for it". A method value
is different: under rc its retain counts the object through the tag. So under the flag a move into a method value
(the move op is a `ThisSymbolRef` / `ThisVirtualSymbolRef` view of a class) is offered too (`fn.usedAfterMoves`).

A class method value is already a view of its object, so its counted unit is the object's (`countedUnitOf`), and the
object's group is what `countedGroup` decides. With the change in 1, that group is no longer refused for the method
value's retains. A local holding method values (`let m = v.get`) is a member of that group too; `countedGroup`'s
per-member type check (the `reachedThroughDescriptor(memberType)` refusal) accepts a local whose stored values are all
method values (builder check, my call: without it every method value kept in a real local stays an error). When the
group is counted:

- the method value op (`ThisSymbolRef` / `ThisVirtualSymbolRef`) is marked with a new attribute,
  `OWN_COUNTED_BOUND_ATTR_NAME` (`__own_counted_bound`), so lowering gives it the object's tag
  (`getBoundObjectTypeTag`: `tagged` becomes `own ? (ownsObject || countedBound) : ..`);
- rc's retains of the method value are kept (`keepCountedOps`, as for any counted value) and marked counted, so they
  lower to `retainClosureBoxExtraOwner` (an extra owner of the object);
- rc's releases of it are kept and go through the tag's descriptor release routine.

A method value that plain own marks `OWN_BOUND_OWNS_OBJECT_ATTR_NAME` (it moved the object in) is not counted twice
(anti-goal 2). My call: when its group is counted, the mark is removed and `OWN_COUNTED_BOUND_ATTR_NAME` set in its
place - rc's ops are kept, so the method value holds an extra owner, not the move. The looped tests check it (a leak
shows as growth).

A method value stored into a field of the object it is bound to (`this.fn = this.m`, a field initializer `fn =
this.twice`) keeps rc's exception: untagged, holding its object weakly (`BOUND_TO_OWN_OBJECT_ATTR_NAME`; USER RULING
2026-11-30, "make bound methods on own object weak"). It is not marked `OWN_COUNTED_BOUND_ATTR_NAME`; its retains count
nothing, as under rc, and the object lives through its other owners (builder check, my call).

### 3. Counting an interface method value

- **Refusal.** `reportShapeOfSecondReference`'s interface-method branch arms the subject (the interface value the
  method is read from) under the flag, as the other shape reports do, so `countRefusedValues` is offered the
  interface's group.
- **Group** (builder check, my call). `InterfaceSymbolRefOp` and `CreateBoundFunction` are not views, so the method
  value's root is the method value itself, not the interface; making them views would change plain own. So an
  interface method value is counted as a unit of its own: its retains and releases go through its tag to the object,
  and the interface need not be counted. This also keeps it clear of `mayHoldDescriptorField(interface)`, a
  module-wide fact that is true once any class in the module has a function-typed field, which would refuse every
  interface group in such a module.
- **Lowering.** `InterfaceSymbolRefOpLowering`'s `!isRefCounted()` branch builds the method value with no tag. When
  the op carries `OWN_COUNTED_BOUND_ATTR_NAME` under own, it takes the vtable's tag as the rc branch does
  (`VTableOffsetRefOp(.., INTERFACE_VTABLE_TYPE_SLOT)`, null for a missing optional method).
- **Risk to check.** An interface over a borrowing record (an object literal whose fields borrow:
  `OWN_RECORD_BORROWED_FIELDS_ATTR_NAME`) has a vtable whose tag names the routine that leaves the borrowed fields to
  their owners (`useOrdinaryVTable`). A counted method value of such an interface must not release the borrowed
  fields; if a test shows that it does, such an interface stays refused.

### 3b. A function-typed interface property filled by a class method (rc and the flag)

`interface HasFn { fn: () => int }` with `class C { fn(): int { .. } }`, and `return o.fn`
(`own_err_interface_method_value_returned`). `fn` is a property, so this is not the method branch of
`InterfaceSymbolRefOpLowering`: the IR is a field read (`InterfaceSymbolRef` giving `ref<func>`), `Load`,
`ExtractInterfaceThis` and `CreateBoundFunction` on an opaque `this`, lowered through `CreateBoundFunctionOpLowering`
/ `getBoundObjectTypeTag`, where an opaque `this` gives a **null tag** - under rc too (builder check: rc stores a null
tag here). So rc counts nothing for the object, and can free it while the returned `fn` still runs on it.

USER DECISION 2026-12-13: fix it in rc and the flag. Where `CreateBoundFunction`'s `this` comes from
`ExtractInterfaceThis` of an interface whose field holds a method of the object (`INTERFACE_METHOD_CELL_TAG`, the
slot a class fills with a method), the bound value takes the tag of what the interface shows from its vtable
(`INTERFACE_VTABLE_TYPE_SLOT`), as an interface method does under rc. Under rc always; under own when the op carries
`OWN_COUNTED_BOUND_ATTR_NAME`. A field that holds a closure or a plain function, not a method of the object, keeps its
own value and is not given the object's tag.

Tests: a looped rc run test of this shape (the object released through every other owner, the method value called
after `churn()`), printing the right output (gc's) and flat in memory from 10000 to 40000 rounds; the same under the flag; and the existing rc
tests of interface method values unchanged.

### 4. What stays an error with the flag

- A method value of an object the function only borrows (`own_err_borrow_bound_method`: `const f = b.m`, `b`
  borrowing `a`) is counted only if the borrowed object's group is countable - the same rule as any value; otherwise
  the error stays.
- A method value whose tag cannot be non-null at run time (a missing optional interface method used after it is
  read) stays an error, unless the null `this` path is shown to count and release nothing on both sides.
- Everything in the non-goals.

## Tests

- A looped run test under rc and the flag (`own_fallback_method_value_loop.ts`) covering at least: a class method
  value stored twice (`h.f = v.get; h.g = v.get`), returned after its object is kept elsewhere
  (`own_err_method_value_used_after`'s shape), passed as a callback while the object is used too
  (`00bound_method_wider_callback`), a method value of an interface (`c = ig.get` after the interface's scope ends),
  an interface method value returned (`return o.fn`), an object literal's method through its interface
  (`const mt = a.print`), and one in a function with a `try` with a throw. Every value read after a `churn()`.
- Memory flat against rc at 10000 and 40000 rounds, and 1000000 for the throw shape.
- The rc test for section 3b (`rc_interface_field_method_value_loop.ts` or similar), under rc and the flag.
- The own error tests that run under the flag join `fallback_general_test`'s run list (expected:
  `own_err_method_value_twice`, `own_err_method_value_used_after`, `own_err_interface_method_value_returned`).
- A stays-error test for each refusal kept on purpose (section 4) that has a shape.
- The full gate as for every family: full ctest, both corpus sweeps, `mm_fuzz.py --own-fallback` plain, `--classes`
  and `--deep` at 300 seeds.

## Left to the builder

- Where exactly the method-value test lives (a helper next to `reachedThroughDescriptor`, or inside the retain walk).
- Section 2's choice for a method value plain own already marks as owning its object.
- Whether `00bound_method_fewer_parameters` (`options.something ?? val.something`, a merge of two method values) is
  in reach once 1-3 land; if it needs the merge rules, it is a follow-up.
- Splitting into two PRs (class method values first, interface method values second) if the first is large.
