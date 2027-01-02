# Limits, and differences from Node

tslang compiles TypeScript to native code. Most everyday TypeScript gives the output Node gives, but it
is not a drop-in replacement for Node or for `tsc`. This page lists what is missing and what behaves
differently, so you can check your program against it first.

Every entry was run on 2026-12-29 with a build of `main` (`2a08da9b1`, Windows x64, `-mm=gc` unless it
says otherwise) and compared with Node 26. An entry with an issue number is a bug, not a decision; other open bugs are in
the [issue tracker](https://github.com/ASDAlexander77/TypeScriptCompiler/issues).

**Read these first.** They change results, and most give no message:

1. [A variable that starts as a whole number is a 32-bit integer](#numbers): write `: number`.
2. [Reading an array past its end is not checked](#arrays).
3. [Strings are measured in UTF-8 bytes](#strings), not UTF-16 units.
4. [An `async` function runs on through an `await` of a value that is ready](#async).
5. [Some type errors are not reported](#type-checking): run `tsc --noEmit --strict` too.

## Numbers

A variable, field, array or parameter with no written type that starts as a whole number is a 32-bit
integer (`s32`) as long as only whole numbers are seen going in. Where its file stores a `number` in it
(`let s = 0; s += 0.5`), it is a `number`. Other files can read an exported declaration, so only the text of
its own file chooses there; a `number` stored in one that stayed an integer is a compile error (20904): write the type.
The same holds for the type arguments of an instance made from whole numbers, `new Map([["a", 0]])`: write
`new Map<string, number>(...)` for an exported one.
A parameter whose default is a whole number is an integer (`int`) always, as if it said so: a `number` given for it is made one, with a
warning (20905), and storing a `number` in it is error 20904.

| Code | Node | tslang |
| --- | --- | --- |
| `export class X { a = 1 }`, then `x.a = 2.5` in another file | `2.5` | compile error 20904 |
| `function f(a = 1) { return a; }  f(2.5)` | `2.5` | `2` (warning 20905) |
| `let a = 100000; a * a` | `10000000000` | `1410065408` |
| `let a = 1, z = 0; a %= z; a` | `NaN` | `0`: an integer can't hold `NaN` |
| `parseInt("x")` | `NaN` | `0`, no warning: it gives an integer, so `isNaN(parseInt(s))` is never true. `Number(s)` and `parseFloat(s)` give `NaN` |
| `class X { a = 1 }` given to `interface I { a: number }` as `i`, then `i.a = v` with a fraction in `v` | stored | a `TypeError`: the field is an integer |

Write the type and all of them give Node's result: `let s: number = 0`, `{ n: number }`, `a: number = 1`,
`const a: number[] = [1, 2]`. Division always gives a fraction: `7 / 2` is `3.5`.

- `typeof` of such an integer gives `"s32"`. The comparison `typeof x === "number"` is still true, also of a `const k = typeof x`.
- `a % 0` is `NaN`, but `0` where an integer is stored, and for 64-bit integers (`s64`, `u64`, or a variable that
  starts above 2147483647).
- `|`, `&`, `^` and `~` of such a 64-bit integer keep 64 bits: after `let crc = 0xffffffff`, `~crc` is not `0`. Write
  `let crc: number = 0xffffffff`, or `0xffffffff | 0`.
- A whole number between 2^53 and 2^63 written in the program is kept exactly: `9007199254740993` prints as written, where
  Node prints `9007199254740992`.
- `bigint` is a 64-bit signed integer. A larger literal is a compile error; arithmetic past the end wraps
  around, and `BigInt("...")` of a larger number gives the largest 64-bit one.

## Arrays

- **A read past the end, or at a negative index, is not checked.** It gives whatever is in memory there, or
  crashes. So `const k = a[i]; if (k !== undefined)` does not protect you: compare `i` with `a.length`.
  With [`--check-reads`](running.md#checking-array-reads---check-reads) such a read throws a `RangeError`,
  and `a[i] ?? d`, `a[i]?.x` and `rows[y]?.[x]` give `d` or `undefined` there, as in Node.
- A store at a negative index throws. A store past the end grows the array, as in Node.
- There are no holes and no `undefined` in a `number[]`: the new elements of `new Array<number>(3)`, or of
  `a[5] = 1` on an empty array, are `0`.
- A typed array gives `0` past its end, not `undefined`.
- `const [a, b] = list` of a shorter `string[]` or `number[]`: `b === undefined` is true for a text, but `b` prints as `null`, and a missing number is `0`. A default,
  `[a, b = "x"]`, and `b ?? "x"` give what they say.
- A class field `items = [3, 1]` with no type is an array of integers. Given where a `number[]` is expected it is copied, and
  what is pushed there is lost: write `items: number[] = [3, 1]`.
- An array given for one whose elements are stored differently, a `number[]` for a `(number | null)[]` or a `(number | string)[]`, is copied: what is pushed to it
  there is lost. One whose elements are stored alike, a `string[]` for a `(string | null)[]`, is the same array.
- **A tuple is a value, not a reference.** `const q = p; q[0] = 9` does not change `p`. A write that would be lost
  like that is compile error 20895; copy with `[...p]` if you want a copy.
  Given for a `readonly T[]` a tuple is copied to an array of its elements. For a `T[]` it is an error: what is written
  to the array would be lost. Write `[...p]`. A field that is `readonly T[]` in one class of the file and `T[]` in another
  of the same name needs it too.

## Strings

- **`length`, `s[i]`, `slice`, `indexOf`, `charCodeAt` and `padEnd` count UTF-8 bytes.** For ASCII text there is
  no difference. `"héllo😀".length` is `10`, in Node `7`. `for (const c of s)`, `[...s]` and
  `Array.from(s)` give whole characters.
- `s[i]` past the end is `undefined`, also in a `const c = s[i]`, but a place that holds a `string` cannot say so: in a
  `let` that is assigned again, a field, or an element of a `string[]` it is `""`. Write `let c: string | undefined = s[i]`. And `s[i] === ""` is `true` there, in Node `false`.
- A `string | number` given as a `string` is no compile error, as it is in TypeScript: a number it holds is made a text.
- A string cannot hold the character `"\0"`: it ends there.

## Objects and classes

- **An object given to an object type laid out differently is copied**, with the warning "Cloned object is used": `const o = { a: 1.5,
  b: 2.5 }; const p: { b: number } = o; p.b = 5` leaves `o.b` as it was. An `interface` with the same fields shares the object.
- A list of objects given for a list of ones with fewer fields, `const ys: { k: string }[] = xs` of `{ k: string; go: number }[]`, is
  another list of the same objects: what is written to `ys[0].k` is seen in `xs[0]`, what is pushed to `ys` is not in `xs`.
- A class held in a field without a written type (`const m = { sq: Square }`) cannot be given as a constructor type (`new (n: number)
  => Shape`): error 20341. Write the type, `const m: { sq: new (n: number) => Shape } = { sq: Square }`.
- **A value of a union of object types is one of them.** `{ x: 1, y: 2 }` can't be given to a
  `{ x: number } | { y: number }` (error 20907): add `{ x: number; y: number }` to the union. A union of *interfaces* takes
  it. There `"y" in v` of an object that has `y`, but not every member of the interface that names it, is a TypeError; and of an
  object made in another module, whose type is not known, `in` goes by the type it was given as.
- An interface can be given as the same one of another type, `Box<string>` as `Box<unknown>`, but not under `-mm=own` (error 20361).
- **A generator that returns another type than it yields** can be looped over and spread, but `next()` of it is error 20707: its result has no place for the
  other type.
- **There are no prototypes.** `Object.getPrototypeOf`, `Object.create(proto)`, and adding methods to
  `Array.prototype` are compile errors.
- **A key that `{ ... } as T` leaves out is there all the same**, unless it is optional: `{} as Record<"a" | "b", number>` prints as
  `{"a":0,"b":0}`, and `"a" in o` is true. It is `0`, `""`, `false` or `null`. Use `Partial<T>`, or a `Map`, for keys that may be missing.
- **A name an enum does not have gives 0.** `Op["none" as keyof typeof Op]`, asserted to be one of its keys, is `undefined` in Node. Look it up
  in a list of the names first.
- **An object has the keys of its type.** A new key on `{ a: 1 }` held as `any` throws a `TypeError`. For keys
  known only at run time use `Record<string, T>`, `Map`, or an empty `{}` typed `any`.
- `Object.keys` follows the order of the declared type, not the order the literal was written in; an interface's methods come first.
- **An optional member given `undefined` is no key**: `const o: { a?: number } = { a: undefined }` has no `a` for `Object.keys` and `in`, as if it
  was left out. Declared `a: number | undefined`, it has one.
- `Object.defineProperty` takes only a plain value, no getter or setter. `Proxy` does not exist.
- `console.log` of a class instance prints `[object Object]`. Give the class a `toString()`.
- A static field written through a subclass changes the base class's field.
- A class declared inside a function has one set of static fields for the whole program, not one per call.
- A field that a test narrowed is checked if a function was called since. If the call changed its type, reading it
  throws a `TypeError`; Node reads the new value. So is a module's variable, or a local that a closure assigns. Where any
  value is taken (`console.log(q)`, a template, an `any` parameter), the new value is read, as in Node.
- Decorators written as functions are a compile error, since they would never be called.
- A match held as `any` has its groups, `index`, `length` and `groups`, but is no array for `Array.isArray`, `Object.keys` and
  the methods of arrays: use `[...m]`. A class held as `any` has no `name`; `o.constructor.name` of its object has.
- A class instance held as `any` can be read as an interface only if the class says `implements` it: `const i: I = a` throws a
  `TypeError` otherwise. Given as its own type, `const i: I = new P()`, any class with the fields will do.
- `s as T` of an interface value whose object lacks a member that `T` requires, where the program reads that member through an
  interface somewhere: the cast is a TypeError, where Node gives `undefined` for the read. So is a member of another type, as
  `w = 7` (an integer) of a class without `implements T` is for `w: number`.
- A program's class cannot have the name of a library class, such as `Map`.

## Functions and generators

- `arguments.length` counts the declared parameters that have a value. Extra arguments are not counted, nor is an
  explicit `undefined`.
- A function has `name` and `length`, but no `toString()`, and you cannot add properties to it.
- `yield` inside a larger expression, and `yield` in a `catch` block, are compile errors. Assign it first:
  `const y = yield 1; const x = 1 + y;`.
- A `var` read before its line gives its type's empty value (`0` for an integer), not `undefined`.
- `eval`, `new Function(...)` and `import()` do not exist: there is no compiler in the finished program.

## Async

- **`new Promise((resolve, reject) => ...)` and `Promise.withResolvers` are not supported**, so a callback API
  cannot be wrapped in a promise. `async` functions, `then`, `catch`, `finally`, `Promise.all`, `race`,
  `allSettled`, `resolve` and `reject`, `for await` and top-level `await` work.
- **An `await` of a value that is ready does not pause the function.** The caller waits until the function
  really has to:

  ```ts
  async function f(n: number) { console.log("a" + n); await Promise.resolve(); console.log("b" + n); }
  f(1); f(2); console.log("sync");
  // Node:   a1 a2 sync b1 b2
  // tslang: a1 b1 a2 b2 sync
  ```
- An `async` function called without `await`, whose promise nobody keeps, throws at the call. In Node the caller goes on
  and the error is an unhandled rejection. Write `await f()` or `f().catch(...)`.

## Errors that end the program

These throw something you can catch in Node. In tslang the process ends:

- using a member of `null` or `undefined` that the types did not show, such as `map.get("x")!.v`
  (use `map.get("x")?.v`)
- running out of stack in a recursion that is too deep

## Type checking

tslang needs the types to generate code, and reports most type errors. It is not a full type checker. These compile
and run, though `tsc --strict` refuses them:

| Not reported | What happens |
| --- | --- |
| A path through an `async` function that ends without `return` (in any other function it is error 20900) | the promise gives an arbitrary value |
| A `string \| null` result given to a `string` | the variable holds `null` |
| Writing a `readonly` property | it is written |
| `new` of an abstract class | the object is made |

**Run `tsc --noEmit --strict` on your sources as well.**

## Modules and Node's library

- `import` reads TypeScript, JSON and ES module `.js` files by relative path. **Packages from `node_modules`, Node's
  modules (`"fs"`, `"timers/promises"`) and CommonJS (`require`, `module.exports`) are not supported.**
- The [default library](https://github.com/ASDAlexander77/TypeScriptCompilerDefaultLib/) has a global `fs` (synchronous) and
  `process` instead. In `process` they are functions: `process.argv()`, `process.platform()`,
  `process.getEnv("PATH")`. There is no `process.exitCode`; call `process.exit(code)`. See
  [process / fs](https://github.com/ASDAlexander77/TypeScriptCompilerDefaultLib/blob/main/docs/process-fs.md).
- Not there: `Buffer`, `AbortController`, `EventTarget`, `crypto`, `Intl.PluralRules`.
- The getters of an invalid `Date` (`new Date("x").getFullYear()`) give a whole number, not `NaN`; `getTime()` is `NaN`.
- `Intl.NumberFormat` ignores the language: `"de-DE"` prints `1,234.5`.
- `localeCompare` ignores its language argument.

## Memory models

The entries above hold for every model. In addition:

| Model | Limits |
| --- | --- |
| `-mm=rc` | Objects that refer to each other in a cycle are never freed ([why, and what to do](memory-models.md#reference-cycles-are-not-collected)). `WeakMap`, `WeakSet` and `WeakRef` need `-mm=gc`. |
| `-mm=own` | Refuses programs whose ownership it cannot prove, so much ordinary TypeScript needs changes ([readiness](own-readiness.md), [rules](own-rules.md)). A function read from an interface's field and passed on, `use(i.f)`, calls what the field holds at the call. No reading of an `any` by key, no calling an `any`, no `setTimeout`, no `WeakMap` or `WeakSet`. `a.push(f())` where `f` gives `a` another array pushes into the new one: the old one is freed there. |
| `-mm=none` | Nothing is ever freed. |

WebAssembly has no `-mm=gc`; see [WebAssembly](wasm.md).

## Releases

All releases are pre-releases (`v0.0-pre-alpha`). There is no stable version yet, and a new one can change behaviour.
