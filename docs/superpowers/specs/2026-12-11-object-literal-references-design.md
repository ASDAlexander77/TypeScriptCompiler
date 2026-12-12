# Object literals are references

Date: 2026-12-11. Issues: GitHub ASDAlexander77/TypeScriptCompiler#1205 (`o === o` is false; `Map`/`Set` keyed by
an object literal never find it) and #1206 (a method's change through one reference isn't seen through another).
USER RULING 2026-12-11: TSLANG_ISSUES item 268's value copy is a bug, so JavaScript's reference semantics apply to
object literals. Status: **design, approved 2026-12-11** with the four recommendations below (USER RULINGS).

**Progress (2026-12-11):** stage 2 is built: a type literal's object type is a reference under `-mm=gc`, `-mm=rc` and
`-mm=none`. USER RULINGS made while building it:

- `-mm=own` kept object types as values until stage 4; teaching its move inference that a variable's record recomposed
  into an object moves out of the variable was stage 4's work.

**Progress (2026-12-12):** stage 4 is built: object types are references under `-mm=own` too. USER RULING 2026-12-12:
  where a second holder of an object would be needed and own cannot prove a move or a borrow (read out of an `any`, out of
  another global, a conversion to another layout), own copies the object, with the "Cloned object is used" warning. An
  interface made of an object of fields is a view of it, as of a class object; a borrowing record (spec 32) may be an
  object box.
- An object given for an object type whose fields are a leading prefix of its own, of the same types, is the same
  object. Any other layout (`{ y; x }` for `{ x }`, a literal's method for a function field) is a copy of the fields,
  with a "Cloned object is used" warning.
- `typeof` of a typed object is `"object"`, of an untyped literal still `"tuple"` until stage 3.
- The iterator result `{ value, done }` stays a tuple (speed).

**Progress (2026-12-12):** stage 5 is built: a kernel's array of an object type is an array of its fields' tuples on the
GPU (ruling 1 (a)), copied in at each launch and back into the same objects after it (a slot with no object gets a new
one: `gpuMap`'s results); one object of an object type is still refused, with the named tuple to give. `gpu.md`,
`memory-models.md` (object literals of every kind are stack-promoted) and `whats-new.md` updated; the boxing design and
the tuple-shape-ambiguity design marked superseded. All five stages are done.

Not yet: stage 3 (every literal boxed) needs stack promotion of literal boxes first; a trial of it grew memory without
end in loops. Declarations print an object type as `{...}`, a named value tuple as `[x: T]`, and one whose names are
no identifiers as `ValueTuple<{...}>`.

The default library's `MapEntry` and `SetEntry` are named tuples (TypeScriptCompilerDefaultLib#143): `Map` and `Set`
keep entries as values in an array grown by `length` and written through `Ref(entries[i])`, which as objects would
have held null. An object as a `Map`/`Set` key is not found again yet, for classes too: every cast to `object` boxes
it in a new `any` (#1256). #1205's own example uses an untyped literal, so it waits for stage 3.

## Intent

In JavaScript an object literal is one object, and every variable, array element, field or argument that holds it
refers to that same object. In tslang a pure-data object literal is a **value**: `{ a: 1 }` and an object type
`{ x: number }` are the same `TupleType` (`!ts.tuple` / `!ts.const_tuple`) as a named tuple `[a: s32]`, a struct
copied on every assignment. So:

```ts
const q: { x: number } = { x: 2 };            // a struct
const r = q; r.x = 5;                          // q.x is still 2 (JS: 5)
print(q === q);                                // false, "Not applicable logical operator" (JS: true)
m.set(q, 1); m.get(q);                         // undefined: each call boxes a new copy (JS: 1)
```

The aim: an object literal and a value of an object type behave as JavaScript objects (identity, aliasing,
`===`, `Map`/`Set` keys) in every memory model and target. Written tuples keep their value semantics.

## Goals

- An object literal expression makes one heap object; every holder of it refers to it. `===` / `!==` compare
  identity; `Map`/`Set`/`WeakMap` keyed by it find it.
- An object type (`{ x: number }`, `type P = { ... }`, an object-literal's inferred type) is a reference type.
- Mutation through any holder (`r.x = 5`, a method changing `this`) is seen through every other.
- Every memory model (gc, rc, own, none), every target (native, wasm, Emscripten), JIT and exe.
- Pure-data literals that don't escape cost what they cost today: stack promotion, then LLVM's SROA, keep them in
  registers.

## Non-goals

- Tuples. `[x: f32, y: f32]`, `[number, string]` and array literals typed as tuples stay values: they are C
  structs for a `declare function` by value (#1190), what tsbindgen emits for a C struct, and the escape hatch for
  code that wants a value type (named tuples already allow `t.x`).
- Classes and interfaces: already references. Literals with methods: already boxed
  (`tslang/docs/object-literal-boxing-design.md`).
- Structural `==` of objects (JS has none).

## Anti-goals (a failure even if the tests pass)

- An object type passed to a C function silently becoming a pointer (see "C functions").
- A pure-data literal in a hot loop that doesn't escape now allocating on the heap.
- `-mm=own` refusing programs it compiles today without saying why (the own readiness corpus must not drop).

## Approaches considered

- **A. A discriminator bit on `TupleType`** ("object" vs "tuple", as `tuple-object-shape-ambiguity-design.md`
  option A), lowering object-shaped tuples to pointers. Every `TupleType` case (351 sites in 43 files) would have
  to check the bit, and a missed one is a silent value copy again.
- **B. Object literals and object types are `!ts.object<!ts.tuple<...>>` (recommended).** The type already exists
  and works end to end for literals with methods since #248/#249: heap block, `PropertyRef` field access,
  pointer `===`, interface vtables over the same block, rc release routines, own "borrowing records" (spec 32),
  stack promotion. This design widens that path from "literals with a method" to "every object literal and
  object type". A missed `TupleType` case meets an `ObjectType` it doesn't handle: a compile error or a crash
  found by the tests, not a silent copy.
- **C. Box only where identity is used** (`===`, `Map` keys, casts to `object`). Copies made elsewhere still
  diverge from JS; #1206 stays.

## How it works today (main 5b9d49d4b)

- **Object literal:** `mlirGen(ObjectLiteralExpression)` (`MLIRGenExpressions.cpp:5873`) boxes when
  `boxAsObject` (`:6163`): there's a method or accessor, or the generator wrapper's `BoxAsObject` flag. Then
  `NewOp(ValueRef<tuple>)` + store + cast to `ObjectType::get(tuple)` (`:6249-6281`), with an rc `RetainOp` and
  own's `OWNED_RESULT_ATTR_NAME`. Otherwise: a `ConstantOp` of `!ts.const_tuple`, or `mlirGenCreateTuple`, a
  `!ts.tuple` value.
- **Object type:** `getType` for a `TypeLiteral` (`MLIRGenTypes.cpp:62-67`) returns a `TupleType`, with a TODO
  "I think it should be ObjectType". `[a: s32]` (`TupleTypeNode`) gets the same `TupleType` (`:58-60`); the two
  can't be told apart afterwards (`FieldInfo` has no origin).
- **Casts:** tuple → interface allocates a new box every time (`castTupleToInterface`, `MLIRGenCast.cpp:7010`);
  tuple → `any`/`object` boxes the bytes every time (`CastLogicHelper.h:311`); object → interface reuses the
  block (`:7146`); object → tuple copies (`:3432`); object → class is an error (`:3475`).
- **`===`:** `ObjectType` compares pointers (`UnaryBinLogicalOrHelper.h:290-324`); `TupleType` and
  `ConstTupleType` fall through to "Not applicable logical operator" → `false` (`:465-473`).

## Design

### Types

- An object type literal (`{ x: number }`, `type P = {...}`, an interface-less inferred literal type) resolves to
  `!ts.object<!ts.tuple<fields>>` (`MLIRGenTypes.cpp:62-67`: the TODO's line). The special cases there stay
  (a lone string index signature → dictionary, a lone call signature → a function type).
- An object literal expression's type is `!ts.object<!ts.tuple<...>>`; `boxAsObject` becomes true for every
  object literal except: a `@value` receiver, a run-time computed key (dictionary), and a literal given a class
  type (built as the instance, as today).
- A literal whose fields are all constant: one allocation per evaluation, as in JS. A module-level
  `const ORIGIN = { x: 0 }` allocates once, at start-up.
- `TupleType` from tuple syntax, array literals and compiler-made tuples (captures, destructuring helpers) is
  unchanged.

### Values and casts

- Assignment, argument passing, return, array element, field: the pointer is copied (reference semantics).
- object → interface: the same block (already). tuple → interface stays a boxed copy (a tuple is a value).
- object ↔ tuple, where TypeScript allows it (an object type given a named tuple, or back): a field copy, as
  today's object → tuple.
- object → `any` / `object` / `unknown`: the pointer (already, `CastLogicHelper.h:331`). So `Map`/`Set` keys and
  `===` through `any` keep identity.
- Spread `{ ...a, b }` builds a new object (field copies). Destructuring reads fields.
- Union of object shapes: stays tagged (USER RULING 11-23, `union-of-shapes-tag`); each member is now a pointer.
- `typeof` is `"object"`; printing is unchanged (`{ x: 1 }`). `DeclarationPrinter` prints `{...}` for an object
  type and `[...]` for a tuple, so the printer ambiguity (`tuple-object-shape-ambiguity-design.md`) ends.

### Performance

- Stack promotion (`docs/memory-models.md`, "Stack promotion") already covers "object literals with methods";
  it extends to every object literal. A literal that doesn't escape lives in the frame; LLVM's SROA then keeps
  its fields in registers, as for a struct today.
- Measured before and after on: the raytracer (classes, unaffected, a control), the GitHub #1144 particle and
  array benchmarks, `07-array-speed.ts`, and a microbenchmark of a non-escaping `{ x, y }` in a loop. An array of
  object literals (`{ x: number, y: number }[]`) becomes an array of pointers: slower to walk than a packed
  array. The documented way to keep a packed array is a tuple element type (`[x: number, y: number][]`).

### Memory models

- **gc / none:** the block is the collector's (gc) or never freed (none), as boxed literals are.
- **rc:** boxed literals' retain on creation and release routines (`OwnershipRoutineLogic.h:2716`, `:3411`)
  apply to every literal. Fields are retained into the block (`mlirGenRetainCaptured`).
- **own:** a literal is a fresh owned block (`OWNED_RESULT_ATTR_NAME`); spec 32's borrowing records cover
  literals holding borrowed values. Today pure-data literals holding owned values are already a known own gap
  (`own-readiness.md` item 9); this design turns more literals into owned blocks, so the own readiness corpus
  (892 files, 728 compile under own) is re-measured at each stage, with `--own-fallback=count` behaving per the
  12-09 ruling (every refusal falls back to rc).

### C functions (#1190)

A `declare function` whose parameter or result is an object type (`(v: { x: f32 })`) took and returned a struct
by value, through the C record ABI. After this change the type is a pointer, which C would read as a struct: the
anti-goal. The C ABI lowering treats an `object<tuple>` parameter or result of a declared C function as the
tuple by value (copy out of the block for an argument, into a new block for a result). tsbindgen keeps emitting
tuple syntax, so its output is unaffected. (Alternative: a compile error asking for a tuple type. See open
question 2.)

### GPU kernels

`docs/gpu.md` lets a kernel take `{ x: number, y: number }[]` as a packed array of structs. With object types as
pointers, such an array holds pointers into CPU memory. See open question 1.

### Interop and compatibility

- Generated `.d.ts`, the JIT cache and object files change shape for object types: the JIT cache key gains a
  format version bump.
- The DefaultLib uses object types in signatures (`fetch`'s `init`, option bags): it is rebuilt, a paired
  DefaultLib PR.

## Staged plan (each a squash-merged PR, full ctest + DefaultLib suites per stage)

1. **Tests first:** `00object_literal_identity.ts`: `===`, aliasing through locals, arrays, fields and calls,
   `Map`/`Set`/`WeakMap` keys, a method changing `this` seen through another holder, spread making a new object;
   registered disabled (BROKEN set) until stage 3.
2. **Object type annotations** resolve to `object<tuple>` (`MLIRGenTypes.cpp:62-67`), with the cast fallout
   (object ↔ tuple, interface, class, union tagging, generics, `DeclarationPrinter`), the C ABI rule and its
   tests. This is the large stage; the boxing doc's five look-through fixes are the pattern.
3. **Every object literal boxed** (`boxAsObject` true), stack promotion extended, benchmarks measured. Stage 1's
   tests enabled.
4. **-mm=own:** readiness re-measured, regressions fixed or ruled on.
5. **GPU** per open question 1; **docs**: `memory-models.md`, `gpu.md`, `whats-new.md`, the two older designs
   marked superseded.

## Testing

Stage 1's identity test under every model, JIT and exe; the existing `00object_ref_semantics.ts` and
`00object_boxed_infra.ts`; `crecord` (#1190) with an object-type parameter; `gpu_structs.ts`; the tsc sweep
diffed before and after (object-type tests should only improve); the own readiness corpus; benchmarks above.

## Rulings (2026-12-11: each recommendation approved)

1. **GPU arrays of object types:** (a) copy each element into a packed buffer at launch and back after, as GPU
   class arguments are copied in and back (USER RULING 12-02), or (b) require a tuple element type and make
   `{...}[]` a kernel error. Recommendation: (a) — existing kernels keep working.
2. **A declared C function taking or returning an object type:** (a) pass the struct by value (copy), as above,
   or (b) a compile error asking for a tuple type. Recommendation: (a).
3. **Named tuples as the value-type escape hatch:** document `[x: number, y: number]` as the way to get a packed,
   copied record (arrays of them stay packed). Recommendation: yes.
4. **Performance budget:** is a slower walk of a `{...}[]` array (pointers instead of packed structs) acceptable,
   given the tuple escape hatch? Recommendation: yes, with the before/after numbers in stage 3's PR.
