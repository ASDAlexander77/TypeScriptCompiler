# Classes as values, and local classes that capture: design

Status: **class values implemented for module-level classes; local classes that capture hold their captures in
the instance (option A)** (2026-12-22); see §5.

## 1. What works and what fails today

**Works:** a class used under another name at compile time.

```ts
const C = A;              // an alias: `new C(3)` is `new A(3)`
const D = class { v = 7; };
```

**Fails:** a class passed or stored as a run-time value.

```ts
function make(c: typeof A, n: number) { return new c(n); }
make(A, 1); make(B, 1);   // B extends A
```

This fails with "failed to legalize operation 'ts.ClassRef' that was explicitly marked illegal". `ts.ClassRef` names a class at compile time only. No lowering turns it into a value, so a class given to a parameter, stored in a variable, an array or a field, or returned, has nothing to lower to.

**Fails:** a class declared in a function whose members read the function's locals.

```ts
function counter(start: number) {
    class Counter { n = start; inc() { this.n += start; return this.n; } }
    return new Counter();
}
counter(2).inc();         // "Expected 1 arguments, but got 0."
```

The members are lifted to module functions that take the captured variables as an extra parameter, the way an arrow function's body does. A call through the object (`c.inc()`), or the field initializers run by `new`, never pass it.

## 2. Classes as values

### 2.1 Representation

A class value is a pointer to the class's vtable. Every vtable already has the pieces a value needs: `.instanceOf`, `.new` (`NEW_METHOD_NAME`, allocation), `.rtti` and the methods. `typeof A` becomes a type, `ClassValueType<A>`, lowered to that pointer.

- **Assignability:** `B`'s value is assignable to `typeof A` when `B` extends `A` and its constructor accepts `A`'s arguments. TypeScript checks the construct signatures structurally; nominal "extends" plus a parameter check is enough here.
- **`ts.ClassRef` used as a value:** it becomes the address of the class's vtable (`ts.AddressOf @A..vtbl`), as the object constructor already stores it.

### 2.2 Construction through a value

`new c(n)` with `c: typeof A` takes three steps:
1. **Allocate:** call the vtable's `.new` slot.
2. **Construct:** call the constructor, which must be reachable from the vtable too. A new slot, `.constructor`, typed as `A`'s constructor; a subclass fills it with its own constructor, which takes the same arguments for an assignable class.
3. **Result:** the result type is `A`.

Static members (`c.create()`, `c.count`) need slots of their own, or a second table the vtable points to. The first version can leave them out: report "static member through a class value is not supported".

### 2.3 Ownership

- **The class value owns nothing:** it points at static data, like a string literal. It is immortal under rc and own.
- **The constructed object:** it is a fresh owned result, like `new A(n)`.

### 2.4 Cross-module

A vtable of a class from a `-shared` library is already addressable (`isDynamicImport`), so a class value can refer to it. The new `.constructor` slot changes the vtable layout. Classes compiled by an older compiler would not have it, so the slot goes at the end, and the layout contract in `docs/interface-vtable-simplification-design.md` gains one entry.

### 2.5 Tests

- a factory that takes `typeof A` and is given `A` and a subclass;
- an array of class values;
- `instanceof` against a class value;
- under gc, rc, none and own.

## 3. Local classes that capture

### 3.1 Options

**A. Captures in the instance.** The class's storage gains a hidden field, `.captured`, holding the capture box (as an object literal's `.captured` field does, `MLIRGenExpressions.cpp`).
- **Filling it:** `new Counter()` in the declaring function fills it from the current box.
- **Reading it:** members read the captured variables through `this..captured` instead of an extra parameter, so a call through the object passes nothing new.
- **Pros:** works for methods, accessors, field initializers and the constructor, and for an object that outlives the function (`return new Counter()`).

**B. One class per declaring call.** Instantiate the class's functions again per capture box. That's impossible without run-time code generation.

**C. Reject.** Report an error for a member of a local class that names a local of the enclosing function, instead of the misleading arity error.

### 3.2 Recommendation

1. **Now:** do C. It replaces "Expected 1 arguments, but got 0" with an error that names the captured variable.
2. **Then:** A.
   - **Boxes are reused:** they're the same capture boxes arrow functions use (`ts.Capture`, `__capture_box`).
   - **Under own:** the box is owned by the instance and freed with it. The instance's release routine releases `.captured`, the way a closure's box routine does (spec 2.5 in the own design document).
   - **Under rc:** the box is counted like any other field.

### 3.3 Interaction with classes as values

A local class used as a value (`return Counter`) carries its captures. Its value then has to be a pair, `{vtable, box}`, not the vtable alone. Keep the two features apart at first: class values only for module-level classes, and an error for a local class that captures and is used as a value.

## 4. Non-goals

- `abstract new () => A` construct signatures. Values of a construct-signature type whose result is not one class
  (`new () => I` of an interface) are supported since #1195, as functions (§5, "Constructor types").
- `typeof` on a class value returning `"function"` as in JavaScript: tslang's `typeof` reports its own kind names. Decide when class values land.

## 5. What is implemented

**The value.** `ClassValueType<A>` (`class_value<...>`, printed `typeof A`) is what `typeof A` of a class
gives (`typeOfQueried`). It is laid out as a tuple of four opaque pointers
(`MLIRTypeHelper::getClassValueStorageType`), not as a vtable pointer alone:
- **`.vtable`:** the class's vtable. An abstract class has one too, though no instance carries it: its
  statics are read through it, and its abstract methods' and interfaces' slots are null.
- **`.new`:** the class's `.new`, which allocates an instance and sets its vtable; null for an abstract class.
- **`.constructor`:** the class's constructor, or null for none.
- **`.rtti`:** the class's rtti, which every class has and no two share.

A pair-or-more layout needs no new vtable slot, so no class's vtable changes (§2.4 is moot). `ts.Cast`
between the value and that tuple, or to the value of a base class, lowers to nothing.

**Making one** (`castToClassValue`, `mlirGenClassValue`):
- **Where:** a class name becomes a value only where a `typeof A` is expected - a parameter, a typed
  variable or field, an array element, a return. A local `const C = A` stays a compile-time alias; a
  module-level `const C = A` or a `let C = A` is not supported yet (the class name has no run-time value of
  the instance type it is given).
- **Assignable:** `B` is a value of `typeof A` when it extends `A` and its constructor takes the same
  parameters (fewer is allowed).
- **Another module's class** is a value too. A shared library's (-shared) has its `.new`, constructor and
  rtti behind the pointers the importer resolves at load time, and its vtable is looked up in the library
  by name. A class without a constructor of its own, whose base is a library's, takes the base's through
  that pointer. Through the value, a library class's static field is read where the library's vtable slot
  points: the field itself, not the importer's pointer to it.
- **A @cpp class implemented here** (its methods have bodies, `isCppVTableImplementation`) is a value: its
  vtable (C++'s layout), `.new` and constructor are as any class's. It has no rtti, so its identity, the
  value's last part, is its vtable, which each such class has of its own. A @cpp class has no statics, so
  nothing but `new` and `==` is reached through its value. One whose objects C++ makes has no `.new` or
  constructor here, and can't be a value (an error).
- **Not yet:** a @value class can't be a value.

**Using one:**
- **`new c(args)`** (`NewClassInstanceFromClassValue`): the arguments are cast to `A`'s constructor's
  parameters, and `.new` is called through the value, its result marked owned and fresh. Then the
  constructor is called with the instance first, when there is one, as any call is made (spread
  arguments, a rest parameter, optional parameters). A value of an abstract class's type is an error.
- **`==` / `!=`:** compare the rtti; a class named beside a value is its value.
- **`typeof`** of a class value is `"function"`.
- **A static method** is called through the value's vtable (ADD_STATIC_MEMBERS_TO_VTABLE). A subclass's
  static method of the same name takes over the slot, so `c.label()` is the label of the class `c` holds.
- **A static field** is read through the vtable too. One that a subclass declares again, of the same
  type, takes over the base's slot (`ClassInfo::getVirtualTable`), so it is the field of the class the
  value holds; the compiler's own (`.rtti`, `.size`) keep a slot each.
- Any other member through a value is an error.

**Constructor types (#1195).** `new (...) => A` of a class `A` is the class value `typeof A`. One whose result
is anything else (`new (s: number) => Shape` of an interface) holds a function:
- **Making one** (`mlirGenConstructorFactory`): a class named where the type is expected (a parameter, a typed
  variable, a return) becomes `C..new_as.<hash>`, a function made once per class and constructor type. It makes a `C`
  of its arguments through C's class value (`NewClassInstanceFromClassValue`) and returns it as a `return`
  statement would, cast to the type's result. Each module makes its own (internal linkage). A constructor taking
  fewer parameters than the type gives (or none) is passed only those. An abstract class, a class whose instance
  is not the result, or a constructor taking other parameters is an error where the class is given.
- **`new c(args)`:** a call of that function.
- **Not yet:** only a class named there is made into one. A class value (`typeof C`), a conditional of classes, or an
  array literal of classes given for the type is still an error ("a value of the constructor type ... is not
  supported").

**Ownership:** the value owns nothing (its parts are static data and functions). The instance `new` makes
through it is a fresh owned result.

**Local classes that capture (option A, #2364).** A class declared in a function holds the locals its instance
members read:
- **Found before the layout** (`findClassCaptures`): the names the members read that nothing in them declares, and that
  are locals of the function, or are read by a function of it that a member calls (`ClassInfo::capturedVars`).
- **The box:** the class has a hidden field, `.captured`, a capture box as a closure's. A local that is written is held
  by reference, so the function, its closures and the instances see one variable.
- **The class's value:** `class C {}` declares a `const C` holding an instance that stands for the class, as the value of
  a class expression does, with the box in it (`mlirGenClassStandIn`). Each time the class is reached there is a new one.
- **`new C()`** gives the new instance the same box, before its constructor runs (`copyClassCaptures`). In a member of the
  class itself the box is `this`'s.
- **A member** reads the locals of `this..captured`, declared as soon as `this` is, so a parameter's default value may
  read them too (`GenContext::capturesInClass`).
- **A subclass** has a box of its own for what its members read; its base's comes from the base's value.

- **-mm=own:** a box would have an owner for each instance, so there is none: the class has a field for each local,
  `.captured.<name>`, given a copy as any field is. A local that is written is an error (20894).

Still an error, naming the variable or the class:
- a static member that reads a local, or a member of a generic class (20519);
- a class used before its declaration, or made in a static member of its own (20892);
- one given as a value of a class or constructor type, `typeof C` or `new () => I`: that value has no place for the box
  (20893);
- a class of the module extending one (20891); `const D = class extends mk() {}` does it.

**Tests:**
- **`00class_values`:** a factory, an array, a return, a field, a class without a constructor, a subclass
  without its own constructor, equality, abstract classes, `typeof`, static fields and methods through
  the value (a subclass's, an inherited one, an abstract class's own); under
  gc, rc, none and own.
- **`import_class_values`** + **`export_class_values`:** a library's classes, and one of this module extending
  one, as values both ways; linked, -shared and -jit -shared, under every memory model.
- **`00cpp_class_values`:** @cpp classes implemented here, made through a value and called through their
  C++ slots (one by hand, as C++ would), in an array, compared; under gc, rc, none and own.
- **`00class_captures`:** classes that read the locals of their function: methods, fields, accessors, constructors,
  subclasses; under gc, rc, none and own. **`00class_captures_written`:** a local that is written, one class per turn
  of a loop, a class in a class's member; under gc, rc and none.
- **`class_value_constructor_error`**, **`class_local_capture_error`**, **`class_field_capture_error`**, **`class_capture_*_error`** and
  **`cpp_class_value_error`:** the errors.

## 6. Mixins

```ts
type Constructor = new (...args: any[]) => {};
function Scale<TBase extends Constructor>(Base: TBase) {
    return class Scaling extends Base { _scale: number = 1; };
}
const EightBitSprite = Scale(Sprite);
```

**A specialization per class.** `Scale(Sprite)` infers `TBase` as the class `Sprite` (its `ClassType`, not
`typeof Sprite`) and specializes `Scale` for it, so `Scaling` extends `Sprite` at compile time, with an
ordinary layout and vtable. Chains (`Loud(Tagged(Sprite))`) specialize the outer mixin for the inner one's
class.

What makes it work:
- **The base's type only:** the heritage clause wants the base's type. A base named by a parameter was read by
  a load emitted at module level, outside the function owning the parameter ("null operand found"); the load
  is erased (`mlirGenClassHeritageClause`).
- **The argument:** a class name given to a parameter declared as a bare type parameter has no run-time value
  of the instance type T is inferred as. The specialization uses the class at compile time only (`extends Base`,
  `new Base()`), so the call passes a null of that type (`classNamesGivenToTypeParameters`). A parameter typed
  otherwise (`f(a: A)` called as `f(A)`) is left as it was: an error.
- **The constraint** (`extendsType` against a construct signature): a class without a constructor of its own
  is made by `new A()`; a method without a return type matches a `void` one (`{ setPos(x, y): void }`).

**Not supported:**
- **A base known at run time:** `function make(B: typeof A) { return class extends B {} }`. `typeof A` may hold
  a subclass of A, laid out otherwise, so it's an error that names the generic form. For the same reason
  `TBase` is not inferred as `typeof A`, and `Scale<typeof Sprite>(Sprite)` does not satisfy the constraint.
- **`applyMixins`** (copying prototype members at run time): there are no prototypes. A merged
  `interface Sprite extends Jumpable, Duckable {}` adds nothing to the class.
- **An integer-initialized field** (`x = 0`) is `s32`, which does not satisfy a `{ x: number }` constraint;
  write `x: number = 0`.

Tests: **`00mixins`** (the handbook's constructor and constrained mixins, chains, a mixin over a class
without a constructor, super calls, a class declared in a generic function) under gc, rc, none and own;
**`mixin_runtime_base_error`**.
