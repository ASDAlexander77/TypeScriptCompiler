# What's new

- `-mm=own`: what an abstract method or getter returns is freed by its caller. Nothing freed it, so memory grew with every call. A function value returning
  an array or an object can be called in a program with an abstract class: that was refused (#3118).
- `-mm=own`: an object held as `object` is freed with what its fields hold, also when the function that made it is not known (#3094).
- `-mm=own`: an `object | null` read as an interface is an error, as an `object` is (20910): it compiled and crashed (#3119).
- An object literal's method in a field of a function type, `const c: { n: number; inc: () => void } = { n: 0, inc() { this.n++; } }`, works on the object itself
  under gc and rc: it worked on a copy made before, and `c.n` stayed 0 (#3112). The method may take fewer parameters than the field's function, and return a
  value where the field's returns none.
- A list of object literals of which only some have a method, `[{ a: 1, m(k: number) { ... } }, { a: 2 }]`: `x.m?.(1)` is called with its arguments (#3088).
- `[{ a: 1, b: "x" }, { a: 2, c: 1.5 }, { a: 3 }]` is a list of `{ a; b?; c? }`, as in TypeScript: a field an object has not was read as 0, false or null,
  or crashed the program (#3114), and `"c" in x` was true for it (#3115). One of such a list said to be a shape of a union, `x as Shape` of
  `{ kind: "circle"; r: number } | { kind: "sq"; s: number }`, is the one its `kind` names.
- A list of objects is given for a list of ones with fewer fields, `names(xs)` of `names(list: { k: string }[])` and an `xs` of `{ k: string; go: number }[]`: it
  did not compile, and the error had no place in the program (#3113).
- `const y = o as Required<T>; y.d = 9`, and `(list[0] as { d: number }).d = 9`, writes to `o`: an object with an optional field was copied, and the write was
  lost without a message (#3121). Where the object itself is used, given for a `Required<T>`, it is still copied, with a warning.
- A property of an interface that a getter fills is used as a field is: `x.pair[1]`, `const [a, b] = x.pair`, `x.items.push(v)`, `x.items.length = 0` crashed the
  program (#3120), and the getter was called at each step of a loop over it and twice for `x.items[0] = v` (#3125). A getter that gives a function fills an
  interface's `make: () => string` (#3126).
- `s as Q` of an interface `S` whose `tag?` is `tag` in `Q` crashed where `tag` was read (#3122); `s as Required<S>` and `s as { name: string }` wrote to a copy
  (#3123). Both are the object `s` holds. `-mm=own` refuses the first, and copies an object with an optional member with a warning.
- A union two of whose members have the same fields (`{ t: "op"; v: string } | { t: "id"; v: string } | ...`) is walked by `for...in`, `Object.keys` and
  `JSON.stringify`: it did not compile (#3110).
- `yield { t: "a", v: m[1] }` in a generator of a union, a field's value one that may be missing, compiles (#3111).
- `new Map([["a", 0]])`, `new Set([1, 2])`, `new Box(1)`: an instance whose type arguments were inferred from whole numbers is one of numbers when its file
  puts a `number` into it, or gives it where one of numbers is wanted. The fraction was cut without a word, and the instance was refused. In a file that
  exports, one made outside of a block stays one of integers, and a `number` put into it is error 20904 (#3106).
- A value given for the type `{}` keeps what it is, as one given for `unknown` does (#3107). `undefined` and `null` do not extend `{}`.
- `Array.isArray(o)`, `Object.entries(o)` and `Object.values(o)` of an `o: object` under gc and rc (#3108).
- `Object.entries({ a: 1 })` can be given for a `[string, number][]` (#3106).
- A value of type `object` is read by `as`: an object type, a class, an interface, an array, a function, and out of an `object | null`. It gave garbage or
  crashed, or was refused, under gc and rc (#3105).
- An override may take a wider parameter than its base's method, `half(x = 4)` or `show(x: string | number)` for `half(x: number)` and `show(x: string)`: called
  through the base it read garbage or crashed. One that can't be converted is an error (#3095).
- `-mm=own`: an array of texts given for a `(string | number)[]` parameter is freed with its texts (#3097).
- A chain of `const` arrows, `a` calls `b` and `b` calls `c`, where `c` reads a `const` declared between them, compiles (#3096).
- A generator with no type written is given for a `Generator<T>` of a wider type, one of texts for a `Generator<number | string>` (#3092), and a loop over it left
  early closes it, as its `finally` expects (#3101). What `next(v)` sends reaches a `Generator<T>`: it was `undefined`, and under `-mm=own` it is an error now (#3100).
  `return f()` in a generator, of an `f` that gives nothing, compiles (#3102).
- A `string[]` is given for a `(string | null)[]`, and an array of objects, functions or arrays for one that may hold null (#3103).
- A class chosen by a condition is given for a `typeof Base` (#3098), and a method is called of objects of two classes, one of which takes an array of a wider
  element type (#3099).
- `-mm=own`: an object in a field stays there when a method gives it through an interface or a base class as `T | null`, or through an override with another number
  of parameters. It was freed after the first call (#3093). `"k" in x` of an `object` is refused under `-mm=own`, where it was always true (#3085).
- An override with a narrower result than its base's method, `text() { return "q"; }` for `text(): string | undefined`, is converted where it is called through
  the base. It gave garbage or crashed (#3090). A class's method may give an object literal for an interface's object type, `object`, `unknown` or `any` (#3091).
- A class whose grandparent implements an interface compiles (#3068), and so does one whose method gives a class where the interface gives an interface or a base
  class, `clone(): Point` for `clone(): Cloneable` (#3063).
- `const` arrows that call ones declared after them may leave out their result types and read `this`, as a parser of `expr`, `term` and `atom` does (#3069). An arrow
  that declares its result may call a local function that reads variables around it (#3070), and a closure reads a `const` by its own value, not through the variable it was
  made of (#3060).
- `if (typeof x !== "string") ... else ...` of an `unknown` has the string in the `else` (#3062). A Record is read out of an array held as `unknown` (#3074), an `object`
  is spread (#3064) and asked for its class, `o instanceof A` (#3075), and `Op[op]` in the `default` of a switch with a case for every member compiles (#3073).
- A list is given for an `Iterable<T>` (#3061), and `new Set(items)` takes an `items?: Iterable<T>`. A function type that gives a union which holds itself,
  `type Code = (env: Env) => Value`, gives the union, not an `any` (#3076).
- `x instanceof Rect` of an `x` that may be missing, what `Map.get`, `find` and `pop` give for a list of an interface, asks the object. It was false of every one
  (#3083). `"key" in o` of an `o: object` looks the key up. It was true of every one (#3085).
- `Base & Scalable<Base>`, a class and an interface together, has the class's fields, accessors and methods (#3082).
- Functions in arrays and unions are found and compared: `handlers.indexOf(f)`, `includes`, and `===` of a `number | (() => number)` (#3081). So is a text in a
  `(string | null)[]`.
- `v as A | B` of a `v` that may also be a string, a number or an array compiles, and throws a TypeError where it is one (#3086).
- `for...in`, `Object.keys` and `JSON.stringify` of an object held as its base class give the keys of its own class (#3067), and those of a list of several classes
  compile (#3066, #3077). An object beside a class in a `Named | object` keeps its keys in an `any` (#3087).
- A generic class first made inside a function: a method that returns `this` as its interface (#3078), and a static list of the class itself (#3079). `Box<string>`
  given as `Box<any>` inside such a class is refused, as elsewhere. It crashed (#3080).
- The texts of `--help` are corrected.
- What a test says of a name is known where an object of a union is made of it: `if (op === "push") return { op, v }`, the cases of a `switch`, and the field of
  `top?.kind === "op"` (#2995, #3000). What follows `if (typeof cur !== "object" || Array.isArray(cur)) return;` is the object (#2998).
- `xs.map((x) => ({ kind: "circle", r: x }))` given to a list of a union, of an interface or of tuples makes objects of that type (#2996), and so does a list of
  object literals with optional fields and callbacks, given to `cols: Col<T>[]` (#2999). `[...js, { name: "z" }]` is a list of what `js` holds (#3017).
- `xs.reduce((a, p) => ({ g: a.g + p.g }), { g: 0 })`, and one that starts from `[0, 0]`, keep fractions. They were cut to whole numbers (#2992).
- `[] as string[]` joined with a `string | string[]`, `all.concat(x)`, takes the elements of a list. It took the list as one element (#3001).
- `for (const k of ["a", "b"] as const)`: `k` is `"a" | "b"` (#2997). `new Map<1 | 2, T[]>()`, `Array<0 | 1>(3)`, and a filter of a list with `null` in it
  compile (#2990, #2993, #2994).
- A method with type parameters of its own can be abstract, and can be called through a base class or a generic interface: `abstract map<U>(f: (v: T) => U): Opt<U>`. The
  object's own class answers; the base class's method was called (#3004, #3022).
- Classes and interfaces declared in a function too (#3029).
- `a.list.push(TABLE[i])` of a list that is a field, with `const TABLE = [2.0, 0.5]` of the module, compiles again; the compiler crashed since alpha176 (#3030).
- An object made of whole numbers and given as an interface by a function that returns it (`const get = () => shared; const s: S = get();`), or in a list or an object that holds it, stays the one object; what was written through the interface was lost (#3023).
- `[1, 2] as const` is a list of `1 | 2`, as `["a", "b"] as const` is one of `"a" | "b"` (#3026).
- Functions that each declare a class or an interface of the same name can each have generic methods in it (#3031).
- A union of literals fits a constraint that each of them fits, `groupBy(shapes, (s) => s.kind)` of `K extends string | number` (#3032).
- A variable or a field that may be missing is, after `t === "(" || t === ")"`, one of those literals (#3033).
- An object is given to a union by what its literal fields can be: `{ op: word as "add" }` to `{ op: "push"; value: number } | { op: "add" | "sub" }` (#3034).
- A function of fixed parameters can be given to a union with a function of a rest parameter, `type Value = number | ((...a: Value[]) => Value)` (#3035).
- A function that returns a class's instance can be given where one returning an interface or a base class is wanted, `function* fib()` as a `() => Iterable<number>`; one returning either of two classes too, and `c ? shape : new Circle()` is of the base class (#3036, #3037).
- A class may override a generic method with one of fewer parameters (#3038).
- A call of an overloaded function gives what its signature says where the signature has type parameters or literal parameter types (`pipe(x, f, g)`, `make("a").href`), and `c ? { href } : { type }` can be given to a union of two interfaces (#3039).
- A generic interface whose methods take classes declared further down has those methods (a visitor), and what a class implements says what a type parameter is (#3040).
- `q[k] ??= isList ? [] : {}` of an `any` keeps the list (#3041).
- `-mm=rc`: an object made in a branch and seen there as its base class, `a ?? (new Derived() as Base)`, is no longer freed at the end of the branch (#3044).
- A class is given as an interface that extends `Iterable<T>` with members of its own, `interface Col<T> extends Iterable<T> { size: number }`, by its `[Symbol.iterator]`; the interface is iterated, spread and given where an `Iterable<T>` is wanted (#3024).
- Accessors fill an interface's field that may be missing, `name?: string`, and an interface with such a field can be seen as its `unknown` version (#3025).
- An interface of one call signature that names itself through a union or an array, `interface F { (a: number | F): number | F }`, is one type everywhere, and is a function to `typeof` (#3042).
- A getter fills an interface's field when it gives a whole number for a `number`, one member of a union, or a subclass (#3043).
- WebAssembly: an optimized program that holds a function of a union's values no longer fails to load with a `CompileError` (#3046).
- A class whose fields hold less than an interface's, `n = 1` for `n: number`, `v = "s"` for `v: string | null`, `pet = new Dog()` for `pet: Animal`, is given as that interface without `implements` (#3047).
- A text missing from a list that is taken apart, `const [name, arg] = "money".split(":")`, is `undefined` wherever it is given: a parameter's default is taken, and it prints as `undefined`. It counted as given, and printed as `null` (#3049).
- `groups[key(item)] ||= []` in a `reduce` into a `Record` compiles for items with a field of several types, `"a" | "b"` (#3050).
- A closure that captures something can be given as a function type with the same rest parameter and a wider result (#3051), and to a union with a function of exactly its type, `number | ((a: number) => number)` (#3053).
- A member is read straight from a call of an overloaded function, `pipe(5, String).padStart(4, "0")` (#3052).
- A value of a union with a list in it is cast to a list of some of its types, `e as string[]` of a `type Expr = number | string | Expr[]`, and so are lists of such lists and a tuple's elements; `e as string | number` too. A value that is no list throws a TypeError (#3055).
- A dictionary read out of a union in a callback, `[j].map((x) => (x as { [k: string]: J })["a"]).join()`, compiles (#3056).
- A dictionary of any values held as `unknown` or `any`, a `Record<string, string>` too, is cast to an object type or an interface: its keys are read (#3058).
- A generator of a declared type, declared in a function, can use the function's variables; the program crashed (#3028).
- A type parameter is found through the interface a generic class implements, `comp(new Ob(20))` of `comp<A>(a: R<A>)` (#3005). `const o: Opt<number> = new Some(2)` is
  made for a `number`; it was made for an integer and gave wrong values (#3021).
- A callback given before the value that says its type, `fold((a, x) => a + x, 0)`, is typed by it, and so is one that is the default of a parameter,
  `key: (x: T) => number = (v) => 1` (#3009, #3010).
- A function that gives an object can be given for one that gives an interface: `() => ({ user: "d", hits: ++n })` for a `() => S` (#2991).
- `const off = this.on(k, () => off())` of a generic method, `Object.fromEntries(...)` in a generic arrow, `JSON.stringify(x)` of a `never`, and `R[K]["r"]` of a type
  parameter `K` compile (#2989, #3006, #3008, #3015).
- `Generator<K, number, void>` is a type, and a generator may return another type than it yields, where a loop or a spread takes what it yields. `next()` of such a
  one is error 20707 (#3007). `new Seq(function* () { yield 1; })` finds the type of a generic class (#3013).
- A class with a `next()` of its own that is iterable, and a class that implements an interface that extends `Iterable`, are taken for what they are (#3003).
- A recursive type with functions, `type Val = number | Val[] | ((...args: Val[]) => Val)`, does not crash the compiler (#3012).
- A `Schema<string>` can be given as a `Schema<unknown>`, and a `Record<string, unknown>` read as an object type; both crashed (#3014). Under `-mm=own` the first is an
  error that says so. An `unknown[]` can be cast to a list of objects (#3002).
- `r["a"] ??= []` of an `any`, and then writing elements and keys into it, works (#3011).
- `const [a, b] = "x".split("."); b === undefined` is true (#3016).
- An interface of a program may have the name of a class of the library, `interface Worker { name: string }`. It crashed the compiler (#3018).
- `-mm=rc`: a reducer that returns an object of a list and its history compiles (#3019).
- A tuple is taken where a `readonly T[]` is asked for, as an array of its elements: a parameter, a field, a result, a list of them. For a `T[]` it stays an error,
  which now says why and what to write, `[...t]` (#2975). The library's own functions that only read take one too: `new Set(t)`, `Promise.all(t)`, `xs.concat(t)`.
- `new Uint8Array([...a])` and `new BigInt64Array(bigints)` of lists of numbers and of bigints: they did not compile (#2985).
- `-mm=rc`, `-mm=own`: what a function holds is given back when the getter or the setter of an interface's field throws, and so is the value the setter was given.
  Each throw leaked them (#2982).
- `-mm=rc`: a `const` joined with two or more texts, `g(s + "-" + i)`, leaked when `g` threw (#2983).
- `-mm=own`: `b.name = s; return s.length` read `s` after it was freed where a class fills the interface's `name` with a setter. A text is copied now, and an object
  used after it is an error that says so (#2984).
- `v.length` of `v: string | number[]` is the length of what `v` holds, and so are `v[i]` and `for (const x of v)`. The length was a wrong number, or the
  compiler crashed (#2957).
- A field of `v: A | B` can be assigned, `v.n = 7`, `v.n++`; and one that holds a function can be called, which crashed the compiler (#2957).
- `v.m(3)` of `v: A | B` calls the method of the class `v` holds where the two methods take different parameters. The first class's was called, with an object of
  the other (#2958).
- A callback may take more than it is given: `each([1, 2], (v: number | string) => ...)`, `show(dogs, (a: Animal) => ...)`. The first gave wrong values, the
  second did not compile (#2950, #2956).
- `pick([{ id: 1, n: "a" }], 1)` of `pick<T extends { id: number }>(xs: T[], id: number)`: the numbers of a literal in a list, in a list of lists, in a field of
  another literal or given to a rest parameter are `number`, as the constraint says. They were whole numbers, and the call read wrong values (#2963).
- The code of a namespace, and the static fields of its classes, run where the namespace is written, among the file's own statements (#2948, #2960).
- The statements of an imported file run among its variables, in the order of the file: `const xs = [1]; xs.push(2); export const n = xs.length;` gave 1 (#2952).
- An arrow function given to a field, a static field or a parameter of a function type is typed by it, in a list and beside `null` too (#2949, #2953). One that
  captures can be assigned to an interface's field (#2954).
- A function field of an interface can be assigned where the object is a literal, `const h: H = { on: () => {} }; h.on = () => ...`, and an optional one too,
  `const h: H = {}; h.on = ...`. The first stopped the program, the second did not compile (#2954).
- A function read from an interface's field stays what it was: `const old = i.f; i.f = a => old(a) + 1`. It was the field's later function, and this called itself
  for ever (#2965).
- An object literal with arrows that capture, given where another literal gave the type, `let p = a => ({ r: b => a + b }); p = a => ({ r: b => a * b * k })`, keeps its
  own captures. Under `-mm=rc` and `-mm=own` they were read or freed as the other one's (#2964).
- Text is taken apart by its characters wherever it is: `for (const c of v)` and `[...v]` of a `string | string[]` or a `string | null`, `const [a, b] = "éx"`,
  `[a, b] = "éx"`, a parameter `([a, b]: string)`. A character outside ASCII came out as its bytes (#2966).
- `for...of` over a string or a union goes over what it began with when its body assigns the variable, `for (const c of s) s = rest`, as over an array (#2967).
- The static fields of a generic class are made where the class is written, after the variables before it, and its static blocks run once, not for each type it is
  used with (#2968). Under `-mm=own` a static arrow function of one used with two types did not compile (#2961).
- `-mm=own`: `cur = c ? inc : neg` of plain functions compiles in a file that exports, too (#2955).
- `const h = c ? nope : g` with an unknown name is an error, not a crash of the compiler (#2969).
- A private field `#c = 0` in which a fraction is stored is a `number`, as `c = 0` was already (#2971).
- `new Map(list.map(x => [x.id, x]))` is a `Map` of the key's and the value's own types, as in TypeScript; it was one of their union, whose values could
  not be used. So is what a callback gives for any `[K, V][]` or `() => [A, B]` parameter of a generic function or class. `[a, b] as const` is a tuple
  under `-mm=own`, too (#2972).
- `-mm=rc`: `const p = c ? ["a" + n, n] as const : ...` holds its text; it was read after it was freed (#2973).
- `-mm=own`: `const [key, item] = ["k" + 1, { n: 1 }]` compiles, as `const key = ..., item = ...` does (#2973).
- A union of tuples without a literal to tell them apart, `[number, string] | [string, string]`, takes the literal whose elements fit; it was refused. A
  function that returns `["ok", n] as const` here and `["err", text] as const` there returns the union of both, which `r[0] === "ok"` tells apart, as in
  TypeScript. `typeof u[0] === "number"` narrows `u[0]`, `[null, string]` is a type, and an `as const` tuple is taken as a `readonly T[]` (#2974).
- `-mm=rc`: `for (const k of t.kids) yield* walk(k)` compiles where `kids` is an `any[]` and `walk` takes an object with text or arrays in it; it was
  "operand #0 does not dominate this use" (#2977).
- `-mm=own`: `const t = list.sort()` at the top level of a file compiles, and so does any other result that is what the call was given (`reverse()`, `fill()`,
  `function id(l) { return l; }`, a method that returns `this`) kept in a variable, returned or stored in a field: an array or an object is counted there. It
  was "'t' borrows the result of ... and cannot be stored" (#2978).
- `-mm=rc`, `-mm=own`: a `throw` inside a `try` with a `finally`, or a `catch` that throws on, gives back what the function made before the `try` and holds in a
  `const` or as a temporary. It leaked once per throw (#2979).
- `-mm=own`: a function can return an object literal with arrows that capture, as a declared type: `(a): O => ({ r: b => a + b })` (#2959).
- `"b" in v` narrows `v` wherever it is written: after `!`, in `||` and `&&`, for a union of classes, and for a field or an element, `"b" in h.v`. So does a type
  predicate, `if (!isB(v))`. Each was "Interface member 'b' can't be found" (#2930).
- An interface value cast to another interface by way of `any` or `unknown`, `v as unknown as B`, reads the members of the object it holds; it read the first
  interface's members in their place (#2928).
- An object cast to an interface that requires a member it does not have is a TypeError that names it, where the program reads that member. Reading it
  crashed (#2929).
- What follows a loop is narrowed by its condition, which is false there: `while (typeof v != "string") { ... } v.length`. It was an error (#2932).
- `break label` in a loop inside the labelled `switch` leaves the switch. It left the loop only and went on into the next case (#2935).
- A function that returns a number in one place and `c ? 1 : 0` in another returns a `number`, beside `null` too. It did not compile (#2936).
- A field or an element made from `b ? 1 : 0` is a number, in which another can be stored, as `let` has it: `o.n = 5` was refused for `{ n: b ? 1 : 0 }` (#2940).
- What is assigned to a parameter narrows it, as it does a variable: `function f(v: string | number) { v = "abc"; return v.length; }` did not compile under `-mm=gc`. So does one of two values (`b ? "abc" : "de"`), and what a block, a `try` without a `catch` or both branches of an `if` leave (#2941).
- A closure can be put wherever a function was first: into a variable of the module (`let cb = () => {}`), a static field, an array (`const hs = [f]; hs.push(x => x * k)`), a field of an object in an array, and a place typed `typeof f`. It was called without what it captured, and read something else or crashed (#2945). A program that puts no closure into such places keeps plain functions there, so with `-mm=own` they are still copied freely.
- `let g = () => 1; g = () => k` with a `number` k: `g` gives a `number`, as does an element, a field and a parameter's default. Its result was cut to an integer without a word. Where the type can't be chosen so, it is an error (#2946).
- `-mm=own`: a variable of the module that no function writes can be read, added to and given away over a call of a function value, `for (const f of fs) s += f(5)`. It was refused, as the call was taken to overwrite it (#2944, #2947).
- Arrow functions inside arrow functions compile in a time that grows with the code: it doubled with each level, and nearly tripled for those given to generic functions, where the tenth level was an error, "Type instantiation is excessively deep" (#2943).
- On Windows the compiler has the stack for deeply nested code, such as programs write: 200 `if`s in one another ended it with no message (#2942).
- An `if` that returns narrows what follows the block, the label or the `try` without a `catch` it stands in: `{ if (typeof v != "string") return 5; } v.length`. It was an error, and with a label a compiler failure (#2937, #2938).
- `"b" in v` of a union of interfaces is true of an object that has `b`, also where the union takes it for another of its types: a class that implements both
  `A` and `B`, given to an `A | B`, was an `A` only, and `v.b()` was never called. Such an object is then read as the type tested for, in a type predicate too.
  Under `-mm=own`, `"b" in v` of one interface asks the object as well (#2927).
- `{ x: 1, y: 2 } as P` cast to an interface with `y: number` reads 2; it read the integer's bytes as a number. An object whose field has another type than
  the interface it is cast to, an `int[]` for a `number[]`, is a TypeError (#2927).
- An object with the fields of several types of a union, `{ x: 1, y: 2 }` for `{ x: number } | { y: number }`, is an error that says what to do: add
  `{ x: number; y: number }` to the union. A literal was an internal error, and an object from a variable lost the fields of the second type without a
  word: `"y" in v` was false (#2925).
- An object literal with a field its type has not is an error at that field, as in TypeScript: `f({ a: "x", c: "typo" })` of `f(o: { a?: string; b?: string })`
  dropped `c`, and a mistyped name with it. It is said where a type is written for the literal: a variable, a parameter, a function's result, an
  assignment, `satisfies`; not after `as`, for a spread `...{ c: 1 }`, or where the type is found from the literal (#2921).
- `Map<string, int>`, or another generic class, first used by a function called from a `for (const k in v)` over a type parameter compiles: it was "'ts.Call' op
  result type mismatch" inside the class (#2924).
- An assignment to `[o.x, o.y]` calls no getter of what it only writes, and those it reads once each: `[o.x, o.y] = [o.y, o.x]` called each getter
  three times (#2920).
- A string keeps room for its hash after its text, 4 bytes, and the default library stores it there at the first lookup: a `Map`, a `Set` or an object
  with string keys finds a key it has seen before without reading it all. `Map.get` takes 13-45% less time in the kernels measured, as fast as Node
  under `-mm=gc`. A string that just filled its block of memory takes 16 bytes more, and a character appended costs about a nanosecond more. A library or DLL
  compiled by an earlier compiler has to be compiled again (#2564).
- A `const`, `let` or caught error of an inner block hides the function, class, enum or namespace of its name, and only in its block:
  `function f() {} { const f = 5; print(f); }` read the function, and after `class A {} { const A = 5; }` a function's `new A()` did not
  compile. A destructured name, `const { f } = o`, and a generic function's name given to a call do so too (#2915).
- `using r = make()` is disposed when an error passes through its block: only `using r = new R()` was. `using r = null` is allowed, and disposes
  nothing (#2912). `-mm=own` takes `using r = make()` inside a `try`, which it refused (#2908).
- The same object literal given for an interface in a generic class of a namespace and in the program compiles: it was an internal error, "redefinition
  of symbol named '...vtbl'" (#2913).
- A `number` stored where a whole number gave the type keeps its fraction: `let s = 0; s += 0.5`, `const o = { n: 0 }; o.n = 0.5`, `const a = [1, 2];
  a.push(2.5)`, `let n = xs.length; n = 0.5`, and the same through another name, `const b = a; b[0] = 0.5`. The fraction
  was dropped, with a warning (20552, 20553) or with none. What goes in chooses the type now; what only whole numbers go into stays a 32-bit integer.
  An exported declaration that its own file's text leaves an integer refuses a `number`, with an error (20904): write the type there. A parameter
  that is an integer, `a: int` or `a = 1`, stays one: a `number` given for it is made an integer, with a warning now (20905) (#2911).
- The same text made twice of the same parts, `take(root + "a" + sep()); take(root + "a" + sep())`, is two texts under `-mm=rc`: they were merged into one,
  read and freed after its release (#2917).
- An object of whole numbers replaced by one with fractions keeps them: `let o = { n: 1 }; o = { n: 0.5 }` gave 0, as did `best = e` in a loop over a
  list, `c[0] = { n: 0.5 }`, and a class field `pos = { x: 0, y: 0 }` replaced, or changed by a function it is given to. Its fields are
  `number`s there, as in TypeScript; an object no `number` is found for stays one of 32-bit integers (#2909).
- A test that narrows a getter, `if (typeof g.u === "string")` or `if (g.b !== null)`, calls it once: it was called once more. `-mm=own` reads a getter
  of a union through an interface where its value stays there (#2899).
- A class field that is a list of whole numbers, `cells = [3, 1, 2]`, is a `number[]`, as in TypeScript, where it is given to something, is given a
  `number`, or the class is exported, has a base class or an interface. It was one of 32-bit integers, copied where a `number[]` is expected: what a
  function wrote there was lost, and the class did not implement an interface's `cells: number[]` (#2885). One read and written by whole
  numbers only stays one of integers, which is faster. So is a variable's list returned as a `number[]`, or assigned one, a `number[]` (#2904), by a function with no written result type too (#2905).
- `-mm=own`: an `any` cast to a function type is checked, as in the other models: a TypeError where it holds no function (#2898), or one of
  another type (#2906). It was called as it is.
- An arrow that captures a local, in an object copied for an interface, `const h = { o: { k: 1, j: 2, run: (a) => a + i } }; const t: T = h.o`, reads
  the local: it read garbage where the interface's fields are numbers. The integer fields of such a literal are numbers, as in one with methods (#2903).
- `{ run: c ? (a) => a + 1 : undefined }` and `{ run: f }` of a `f?: (a: number) => number`, given for an interface's `run?: (a: number) => number`,
  call that function: the first read its arguments one off, the second was refused (#2902).
- `list.push(c ? { a: 1, b: 2 } : { b: 2 })`, `unshift` and `splice` of a chosen literal store the right object: it was read as another one, or
  crashed (#2900).
- `new Service({ run: (a) => a + 1 })` compiles in a function, and so does an arrow in a literal that is returned or a default by choice,
  `return c ? { run: (a) => a } : { run: (a) => a + 1 }`. Given to an interface, such a choice crashed (#2901).
- `-mm=own`: an object or a list that a parameter's default makes, `f(b = new Box())`, is freed when the function returns, also where `f` gives
  it to calls that only read it (#2895).
- `-mm=rc`: what a getter made is freed where nothing reads it, `g.made;` (#2896).
- `c ? undefined : undefined` given to an optional function compiles: it crashed the compiler (#2897).
- A getter runs once each time it is read: one whose result nothing used did not run, and one of an interface ran twice in `o.p ||= v` and ran
  where it was only written (#2877).
- `const k = typeof v; k === "number"` is true of a number, also in a `switch (k)`: the name was compared with tslang's own, `s32` (#2889).
  Tested twice in a generic function it crashed the compiler (#2887).
- `ready && start();`, `ready || start();` and `x ?? start()` compile where `start` returns nothing, and where the right side throws (#2888).
- A field of type `T | undefined` that holds `undefined` is a key of its object, for `Object.keys`, `for...in`, `in`, spread and rest; one
  declared `a?: T` that was not given is none, in a mapped type too. A class's field is a key from the start, `a?: T` too, as in Node (#2886).
- `Pick` and `Omit` keep the optional members of an interface optional, and `Q["a"]` of one is `T | undefined` (#2890).
- `const { b, ...rest } = new C()`: the rest has the fields of the class and of its bases, and no `.vtbl` (#2891).
- `Object.keys` of an interface with a function member works; an `any` can be cast to such an interface, and the cast throws where a function
  of the object can't be given to it (#2892). An optional function given `undefined` is `undefined` (#2893).
- A file taken in by `/// <reference path>` can name the classes, interfaces and enums of the file that has the reference in its
  signatures (#2881).
- `-mm=rc`: an element written with a call's result inside `?:`, `&&` or a loop's condition compiles, `x === uf[x] ? x : (uf[x] = find(uf[x]))`
  (#2878).
- `-mm=rc`, `-mm=own`: `await` inside `?:`, `&&`, `??`, a loop's condition or a switch case compiles (#2879).
- `own ? this.d : [3]`: a list of whole numbers beside a `number[]` is a `number[]`. It made a union, which could not be written into (#2882).
- A fraction stored in a list or an object whose type came from whole numbers, `const a = [1, 2]; a.push(2.5)`, is warned of (20553), also
  where the list is given to a function (#2883). `fill` of such a list stores the whole part: it stored the bits of the fraction (#2884).
- The JavaScript host of a wasm program has the default library's `crypto`: hashes, HMAC, random bytes (#2874).
- `-mm=own`: an object taken out of a field and returned, `const h = this.h; this.h = null; return h`, leaked: the caller was told it
  still belongs to the field. It is the caller's now, also through `this.h!`, a `let`, after `if (!h) return null;`, and with `this.h = h.next`.
  A list can be taken the same way, `const l = this.items; this.items = []; return l`, which was refused. Where the field may keep the
  object (`if (b) this.h = null; return h`) it is counted, with a warning. A borrow another method returned (`const h = this.top();
  this.h = null; return h`) is an error: it leaked too (#2873).
- `-mm=own`: `t.l = insert(t.l, v)` compiles for an optional field, `type T = { v: number; l?: T }`, where every object of the program
  seen as a `T` has the field (#2867).
- `-mm=own`: the head of a list can be taken off it: `const h = this.h; this.h = h.next; h.next = null; return h` (#2872).
- `-mm=own`: a `let` given to a field of an object literal that is returned, pushed or stored compiles, `let l = mk(); return { v: 1, l };`,
  also a union value that goes into its own replacement, `left = { kind: "bin", left, right }` (#2871).
- A generic function with a `T` of its own that names a generic class with a default, `function serve<T = u8>(h: (url: string) => Box)`
  of a `class Box<T = u8>`, made the class for the function's `T`, and its methods could not be found (#2870).
- `-mm=own`: a local returned on one way, not on a second, and on one of two after that was released twice (#2836).
- **`// @check-reads true` or `false` at the top of a file** switches `--check-reads` for the array reads of that file, as
  `// @strict-null` does for strict null checks: see [running.md](running.md#options-in-a-files-comments).
- A `/** @jsx h */` comment in a file made its `/// <reference path>` and `no-default-lib` comments ignored.
- **A number given for a `string` in a field or an element is an error**, as an assignment of it is (#2833): `const p: { name: string }
  = { name: 5 }`, `const t: [string, number] = [1, 2]`, and a text for a number or a boolean. It was converted. A rest argument still is.
- **An object literal given to a generic function is made for its parameter's type** (#2832): `run(1, { mode: "b" })` of `run<T>(v: T,
  o: Options)` with `mode?: string | number` did not compile, nor did an object made before given for such an interface.
- **A generic interface with a default for its `T`, named by a function with a `T` of its own** (#2831), took the function's in place of the
  types it names.
- **A generic class can name a class declared further down.** `class Box<T>` whose body says `x instanceof Store` or `Store.count` did
  not compile, or crashed the compiler, when it was used above `class Store` (#2837). In the default library a class with a
  `Uint8Array` field broke every program (#2834).
- A function that declares a class, a function or an object with methods of its own can read a static field of a class
  declared further down in the file, or ask `instanceof` of one: it was an error, "redefinition of symbol", or crashed the
  compiler (#2839).
- `-mm=own`: a recursive function may change the tree it walks (`[t.l, t.r] = [t.r, t.l]; invert(t.l); invert(t.r);`), and two fields of an object type can be exchanged (#2863).
- `-mm=own`: a local moved in several arms of an `if` or a `switch` and not in another compiles, after a loop that refills it too (#2862).
- `-mm=own`: `this.h = this.h?.next`, `this.h = this.h ? this.h.next : null`, `this.h = this.h?.next ?? null` and `this.h = this.h && this.h.next` compile, and the same of a local that owns its list: `while (h) h = h.next` (#2866).
- `-mm=own`: a function that returns a literal of its parameter, `function cons(v, next) { return { v, next }; }`, may be given what its result replaces: `list = cons(v, list)`, `l.head = cons(v, l.head)`, also through another function, an arrow function or a method (#2858).
- `-mm=own`: a method may be given a field its result replaces and `this` with it: `this.root = this.insert(this.root, v)`, `t.left = this.insert(t.left, v)`. Refused where the method uses a field of `this` that holds an object (#2858).
- `-mm=own`: an array's element may be moved into the literal, or given to the constructor or function, that replaces it: `b[i] = { key, val, next: b[i] }`, `b[i] = new Entry(key, val, b[i])`, as the insert of a hash map does (#2860).
- `-mm=own`: a field given to a call that refills it (`l.head = push(l.head)`) was read as `null` by the called function when that function read it again through a global. Such a call is an error now (#2865).
- `-mm=own`: two elements or fields can be swapped through a local, `const t = a[i]; a[i] = a[j]; a[j] = t;`, as by `[a[i], a[j]] = [a[j], a[i]]` (#2859).
- `-mm=own`: a local moved and refilled in a loop may be moved on some paths only after it: `for (...) { rows.push(row); row = []; } if (row.length) rows.push(row);` (#2861).
- `-mm=own`: a list of an object type can be changed while it is walked, `while (p.next) { if (p.next.v === v) { p.next = p.next.next; return; } p = p.next; }`, as one of a class (#2858).
- `-mm=own`: `list.head = { v, next: list.head }` compiles, also for a field of an array's element, `slots[b].h = { v, next: slots[b].h }`; `list.head = add(list.head, v + 1)`, with a computed argument, too (#2855).
- `-mm=own`: `this.b = add(this.b, this.b.s)`, a text of the same object given beside it, used the text after it was freed (#2857).
- `-mm=own`: `t.left = insert(t.left, v)` compiles for an object type that names itself, and `list.head = add(list.head, 1)` for a class too (#2850); an object of an object type can be used after the field it was read from is replaced (#2851).
- `-mm=own`: a `Set` or a `Map`'s keys can be given to an `Iterable<T>` parameter (#2854).
- `-mm=own`: a `Map` or a `Set` of arrays or objects is refused with the reason first; in some functions only errors that follow from it were printed (#2852).
- A method called on the result of a call with a wrong argument, `make(new A()).run("x")`, in an arrow, a generator or an `async` function crashed the compiler (#2853).
- `-mm=own`: a default library that is not built for it, or not with `--di`, is said before the compile, not after errors inside `lib.generics.ts` (#2845).
- `-mm=own`: two texts can be swapped, or one replaced and returned (`const t = a[i]; a[i] = a[j]; a[j] = t`) (#2846).
- `-mm=own`: `n > 0 ? { ok: true, v } : { ok: false, e }` can be given to a union of object types; in every memory model each branch now makes the object directly (#2847).
- An object literal with a field chosen from two texts, `{ b: n > 0 ? "p" : "z" }`, can be given to a union of object types (#2848).
- `-mm=own`: an object literal's field can be a chosen text or array: `{ b: t ?? "none" }`, `{ b: n > 0 ? "p" + n : "z" }` (#2849).
- `-mm=own`: the result of `c ? "s" : 1` can be printed, joined to a text and given to a `string | number`, and a `string | boolean` can be printed (#2842).
- `-mm=own`: a parameter's text can be read through `c ? x : x + 1`, or a `string | number` parameter printed, before the parameter is returned or kept (#2843).
- `-mm=own`: an `any` can be narrowed twice, `if (d instanceof A && d instanceof B) d.m` (#2841).
- **An interface of the default library can name a class like `Uint8Array` in a member** (#2812): no program compiled.
- **A function that names itself in its body names the closure that runs.** A nested function given to a call from its own body
  (`function tick() { ...; setTimeout(tick, 1); }`) did not compile without a written return type (#2827), and one called from an
  arrow in it (`setTimeout(() => tick(), 1)`) was an internal error (#2829; under `-mm=own` it is a plain refusal). Under `-mm=rc` a
  `const` arrow that calls itself was never freed, nor what it captures (#2826). Recursion through such a function no longer
  makes its captures again for each call: 2 times faster and more.
- **A nested function is equal to itself** (#2828): `bus.on(onTick); bus.off(onTick)` took nothing off when `onTick` captures a variable.
- **The fields of a `Record`, `Partial`, `Pick`, `Omit` or `{ [k in K]: T }` are in the order the keys were written in** (#2824):
  `const r: Record<"on" | "off", number> = { on: 1, off: 2 }` was `{"off":2,"on":1}` to `JSON.stringify`, `Object.keys` and `for...in`.
- **Under `-mm=own` such a type is an object, as every other object type is** (#2825): a write to one by a closure or by a key was lost
  with no error, and one to a parameter was refused. The same without the default library in every model. `--own-fallback=count` takes
  an object literal of values read out of a parameter (`{ ...todo }`, `{ a: h.inner }`), which it refused.
- **A field made `null` or `undefined` in an object literal is of the type the object is given to** (#2818): `const node = { v, next:
  null }; this.head = node` made a copy, so a list built that way lost its elements, and `const st = { user: null }; login(st)`
  left `st.user` null.
- **`f(x) === false` of a function that returns `void | false`** (#2819) was always false, as was `=== "s"` of a `"s" | undefined`: a
  callback that stops a loop by returning `false` did not.
- **An `any` given to a `T | null` or a `T | undefined` is checked and converted as one given to a `T` is** (#2813): a null was 0 in a
  `number | null`, and an object, an array or a function was garbage or a crash. `<T | null>value` of something else throws, as `<T>value` does.
- **An `any` holding an array of objects can be given to an array of another object type or an interface** (#2814), each element
  converted; under `-mm=own` it is a `TypeError`, not a crash.
- **`Record<string, unknown>` from `JSON.parse`** (#2810) threw.
- **An object literal pushed into an array of a union told apart by a field, returned by a short arrow function or written as a
  parameter's default** (#2811) is of the member its field names; it did not compile where a field needed converting.
- **The JIT cache and `export =`** (#2822): a program importing a module that says `export = X` (`import x = require("./m")`,
  `import * as x from "./m"`) did not compile once it was changed and run again, and one importing a JSON file did not on its second run.
- **Classes in a dictionary, a `Record` or a `Map` of a constructor type** (#2820): `const kinds: { [k: string]: new (n: number) => Shape }
  = { sq: Square }; new kinds[k](2)`. A key that is not there throws.
- **Compile now**: `x![0]` and `f!(1)` of a `T | null | undefined` (#2815), `["btn", active && "active"].filter(Boolean).join(" ")`
  (#2816), and `(([a, ...r]) => ...)(xs)` (#2817).
- **With `--check-reads`, `a[i] ?? d`, `a[i]?.x` and `rows[y]?.[x]` outside the array give `d` or `undefined`** (#2806), as in
  JavaScript, where they threw a `RangeError`. Without the option an array read stays unchecked. `a[i] ??= v` of a `number[]` is checked too (#2807).
- **A value out of a branch in a branch is held over the call after it under `-mm=rc`** (#2808): `(c ? o.a?.[0] : undefined)?.t +
  o.change()`, where the call replaces `o.a`, read freed memory.
- **`xs.sort((a: number, b: number) => a - b)` sorts `const xs = [3, 1, 2]`** (#2802): an array of integers was copied into one of
  numbers for a function of numbers, the copy was sorted, and `xs` stayed as it was, with no error. An array in an object
  literal (`f({ k: [3, 1, 2] })`, `const o = { k: [3, 1, 2] }; f(o)`), one given as a `Record`, and the one `forEach` gives its
  function as a `number[]` are the array itself too.
- **`[a, ...r] = xs` of an array** (#2803) did not compile, or left `r` no array.
- **What an `any` holds is read and called as in JavaScript** - in `-mm=gc` and `-mm=rc`, where an `any` is read by key:
  - `m[0]` of a match, a typed array or a class with an index signature, and `m.groups.k` (#2794);
  - `<`, `>`, `<=` and `>=` of strings, which were always false (#2796);
  - functions without parameter types: `g(x => x * 3)`, `m.forEach((v, k) => ...)` of a `Map` or a `Set` crashed (#2797);
  - `sort(compare)` and the others that change an array, `toString()`, `valueOf()`, `keys()`, `entries()`, `normalize()` and
    `o.missing?.()` threw "not a function" (#2798);
  - `instanceof Map` and `instanceof Set`, and `[a, b] = v` (#2799);
  - `e.constructor.name` and `e.constructor === RangeError`, in a `catch` too (#2804);
  - a function after `typeof f === "function"`: `f(1)` was refused as "a value of type 'Opaque'" (#2801);
  - `JSON.stringify` calls its `toJSON`: a `Date` is its ISO text (#2800; with the default library built from now on).
- A compile error in a program that reads an `any` is reported alone, not after five about the compiler's own helpers (#2795).
- **Functions that call each other many levels deep compile again** (#2792): with `--opt` every function was copied into its
  callers without a limit. Ten levels of functions, each calling the one before twice, did not finish compiling in 25 s and
  take 0.2 s. A function too long to copy stays a call, and LLVM's inliner decides.
- **An object asserted through `unknown` is not freed twice under `-mm=own`** (#2793): `x as unknown as T` of a parameter.
  `const u: unknown = x` takes the object, as an `any` does, and is an error where it cannot.
- **A file's own `const` object given as an interface is shared under `-mm=own`** (#2790): `g(o)`, where `g` takes an
  interface, gave the function a copy of the top-level `const o`, and what it wrote was lost. A `let`, an exported `const`
  and an element of a literal are copied as before, with the "Cloned object is used" warning.
- **An interface value asserted to a wider interface has the members its object has** (#2789): `(s as T).w` of an `S`, where `T
  extends S` adds `w`, crashed. So did a type predicate's `s is T`.
- `find` and `findLast` with a type predicate give what it says: `l.find((s): s is Rect => ...)` is a `Rect | undefined` (#2787).
- `v as string` of a `number | string | null`, or of a union with a function, was refused (#2782). A function in a union made a
  text is named in the error; as `(() => number) | null` its code was read as the text.
- A `number | null` given as a `string` is an error, as a `number` is (#2788).
- `-mm=own`: `filter` with a type predicate says which element cannot have a second owner, not that a member is missing (#2783).
- `-mm=rc` and `-mm=own`: **`try`/`catch`/`finally` in a file's own code compiles** (#2768), and so does one in a function with
  another function that has an `e` of its own (#2776): "operand #0 does not dominate this use".
- **A null held as an `O | null` and given to a wider union, `O | string | null`, is null there** (#2779): `console.log` and
  `instanceof` read the object through it and crashed, and an interface's null was not `=== null`.
- **A variable that a closure assigns is narrowed in that closure** (#2771): `last = [a, b]; if (last) { const [x] = last; }` was
  refused, and `typeof v !== "string" && v` of a `number[] | string | null` crashed (#2778).
- `{ ...o, z: 1 }` of an `o: O | null` after `if (o)` (#2772).
- An unknown type name beside an arrow function without parameter types is reported; the compiler crashed (#2780).
- **`f().catch(g).finally(h)` where the handlers capture different variables** (#2773): "using value defined outside the region".
- **Arrays of a few texts are arrays of strings in arrays and in fields too**: `("#" | ".")[][]` as `string[][]` (#2769), `{ k: "x" |
  "y" }[]` as `{ k: string }[]` (#2774); and `[1, "b"]` in a variable is given as a `(string | number)[]` (#2777).
- `Uint8Array.from` and the others take a `Set`, a `Map`'s keys, a generator and `{ length: n }`, with a function to map by (#2775).
- **A sieve is up to 3.7 times faster** (#2770): a loop that stores at a step, `for (let j = k * k; j < n; j += k) s[j] = 1`, was made a
  vector whose every element was tested and stored by itself.
- **`@npu`: a function that a call launches on the NPU**, as `@gpu` does on the GPU: `blend(n, a, b, out, 1.5)` is
  `npuLaunch(blend, n, a, b, out, 1.5)` ([npu.md](npu.md#launching-by-calling-npu)).
- `-mm=rc` and `-mm=own`: **an object given as a type of fewer fields gives back all it holds** (#2764): `function mk(k): { f():
  number } { return { f() { return k; } }; }` leaked what `f` captured at each call, and `{ a, b }` returned as `{ a }` its `b`.
- `-mm=rc`: `(a as number[]).length` and `(a as number[])[i]` of an `any` no longer count the array up and down at each read (#2766).
- `-mm=rc`: a text or an object made in a block at a file's top level and captured there by a closure or a class was never given
  back: each turn of a loop leaked it (#2762).
- `-mm=rc`: a value read before a call that gives its place another one is kept to its last use in `o.a?.[f()]`, `o.tup[1].t + f()`
  and `switch (o.t) { case f(): }` too (#2763: they read freed memory).
- `-mm=own`: a class in a function can read a `const` text of it, `const k = "s"; class C { f = k; }` (#2761).
- **A function reads the file's variable where a block has one of the same name** (#2760): with `const h = 1; { const h = "s"; }`,
  `function r() { return h; }` crashed. The same with a `for` or `catch` variable, and with functions of the name.
- `o.tup[o.change()]` of a tuple reads the tuple before its index is evaluated, as an array is (#2759).
- **Two blocks at a file's top level can each have a `const h = () => ({ f: () => ... })`** (#2758): the second was made with
  the type of the first, or of a `const h` of the file, and refused.
- `-mm=rc`: **`o.items[o.change()]` where `change` gives `o.items` another array** read the first one after it was freed (#2757).
- `-mm=rc`: an object literal that does not leave its function, `const o = { f() { return k; } }`, gives back what its methods
  capture: 32 bytes and the captured text were lost for each one (#2756).
- **A function of an object shape can be given as one of `any`** (#2741): `listeners.push((p: { n: string }) => ...)` of
  `((p: any) => void)[]` was refused. So can one be whose rest parameter is a tuple, or an array of other elements, as
  `(...a: any[]) => any` (#2745, #2751), and a module's `const` be written with other parameter types than its function
  (#2743). A function that took a string from an `any` inside a generic function did not link (#2747).
- **A callback's empty array is of the type asked for** (#2742): `const g: Edge[][] = xs.map(() => [])` was refused.
- `all.indexOf(f)` of a function of another type than the elements' (#2744).
- **A function inside a function reads the variables of a block at a file's top level** (#2746): `for (let i = ...) { a.map(x =>
  b.filter(y => y > i)); }` was refused, "value defined outside the region". So do a generator and a class's methods declared there.
- **Members of a union told apart by a field of two values**, `{ k: "add" | "mul"; l: number }`: a `switch` over them all needs
  no `return` after it (#2748), and `=== "num"` narrows, an object literal finds its member, and `any` is read as it (#2749).
- **Classes are told apart by a literal field** (#2750): `kind: "a" = "a"`, `readonly kind = "a"`, `kind = "a" as const`.
- **`const got: number | undefined = yield x` is `undefined` where `next()` is given nothing** (#2752): it was `0`.
- **An array held as `any` is read as tuples, arrays and unions** (#2754): `const a: any = ["k", 1]; a as [string, number]` threw,
  `[["k", 1]] as [string, number][]` gave `0`, `[[1, 2]]` as `number[][]` gave `NaN`, and as a union's array it crashed.
- `-mm=rc`: the array made of an `any` that holds integers, `use(a as number[])`, or by a branch, `use(c ? [...q, 1] : q)`, is
  given back where nothing keeps it (#2755).
- An object held as `any` that has no `l` is taken where `{ v: number; l?: any }` is wanted (#2753).
- **A generic method can be called with `?.`** (#2733) on an object that is never undefined or may be null, `p?.id("a")`: it failed
  in lowering.
- **An object literal with a function can be given to a generic method whose type argument is written** (#2728):
  `p.once<string>({ f: (s) => s + 1 }, "a")` was refused, "generic function should be used in 'const' variable declaration".
- **A generic method can be called again with an arrow function** (#2716). The second `p.fold<string>((s) => s + 1, "a")` was
  refused, "can't assign '() => void'", as was `reduce<string>(...)` of a typed array.
- **A function of numbers is taken where the elements are `f64` or `f32`** (#2717): `new Float64Array(3).map(sq)`, `filter`,
  `reduce`, `sort`, and `new Float32Array(3).map(sq)`.
- `--emit=jit` with its cache prints **the errors of files compiled at the same time one after another** (#2785): they were mixed,
  one's place and text apart, where several files of a program had errors.
- **A `switch` compares as `===` does** (#2704). A number, an `any`, an `unknown` or an optional was made the integer a case is:
  `2.5` went to `case 2`, and `NaN`, `Infinity` and `undefined` to `case 0`. Whole cases of a number are still a jump table.
- **A function that can end without a `return` is an error** (20900) when its written type does not include `undefined`, as in
  `tsc --strict` (TS2366): `function f(a: number): number { if (a > 0) return 1; }` gave `f(-1)` whatever was there (#2700).
  A `switch` over every member of a union, `while (true)` and a call of a function that returns `never` need no `return`.
- **`n % 0` of two integers is `NaN`**: it ended the program (#2698), as did `-2147483648 % -1`. The remainder of two integers
  is a `number` unless the divisor is a constant other than 0; where an integer is wanted (an index, `| 0`, a variable of
  integers) it is still one, and `0` by zero. So is that of 64-bit integers.
- **`s[i]` past the end of a string is `undefined`** (#2699): `while (s[i] !== undefined) i++` ran on behind the string, and
  printing `s[i]` there crashed under `-mm=rc`. A `string` variable, field or element given it holds `""`.
- `with (o) { ... }` as the only statement of a file that runs crashed (#2701).
- **`--check-reads`** (off by default) throws a `RangeError` where an array element is read past the array's end or at a
  negative index: `Invalid array index: element 3 read of an array of 3`. Without it such a read is not checked, as before:
  it gives what the memory there holds, or crashes. See [running.md](running.md).
- **A field narrowed by a test and then given another value is read as what it holds**: `if (typeof o.p === "string") {
  o.p = 5; print(o.p); }` crashed, the number taken for the address of a text; the same for a write in a branch or a loop,
  and for one of `o` (#2670). After `if (this.p === null) { this.p = make(); this.p.x }` it is narrowed to what it was given.
- **A closure made in a loop inside a `switch`'s case has the variables of its own turn**: `case 1: for (const x of [4, 5, 6])
  fs.push(() => x);` gave `6,6,6` (#2681). The same in a generator, for a variable that is not assigned again (#2682).
- **A field narrowed by a test and changed by a call is checked where it is read again** (#2678): `if (typeof o.p === "string") { change(o); o.p.length }` crashed
  when `change` made `o.p` a number. It is a `TypeError` now, one that can be caught, as is a read of a field narrowed from `null`. A test after the call
  (`if (o.p === null) return;`, `o.p?.x`, `typeof o.p`) sees what the field holds. The check is a compare (for a class told apart from others, an `instanceof`), made only where a call, an accessor or an
  `await` stands between the test and the read. In a GPU kernel it is a trap.
- **A module's variable narrowed by a test is checked after a call too** (#2692): `if (c !== null) { change(); c.v }` read the value `c` had at the test. It is
  read afresh: a second test sees the new value, and where it is no longer of the type tested, a TypeError is thrown. So is a local that a closure
  assigns, read in the function or in a closure that captured it. What takes any value (`console.log(q)`, a template, an `any` parameter, a variable
  declared with the union) takes the one held now. Only a variable that a function of its file assigns is checked.
- A field of a union of interfaces may be tested again after a call, and a `number | string | undefined` field read after one compiles (#2697).
- **A closure of a generator reads and writes the generator's own variable** (#2688): `let n = 0; const next = () => ++n; yield next(); yield n;` gave `1, 0`.
  The variable is held in a box that both use, and that lives as long as the closure does: under `-mm=rc` one called after the generator was gone read freed
  memory (#2706). The same in an `async` function.
- **Async functions that wait for each other, more of them than the computer has cores**, finish (#2724): a recursive `async` function 40 deep hung
  on a computer with 24 cores, each waiting call holding one of the threads that run the others.
- **Functions of a block may call each other in any order** (#2687): `{ let i = 1; function g() { return h(); } function h() { return i; } g(); }` crashed, and
  `const` arrows that call each other in a block were refused. A function of a block hides a variable or a function of the same name outside it (#2710).
- **A callback in a block of the module's code captures the block's variables** (#2711): `for (let i = 0; i < 2; i++) few.forEach(x => { console.log(x + i); });` was refused.
- **A method of a union of shapes may be called and read** where its type differs from shape to shape: `{ run: () => string } | { run: () => number }` (#2686, #2707),
  as may one of a class or a shape. An object whose method returns less than the shape says, or nothing beside a number, is taken (#2705, #2713).
- An object of a class given to a union of interfaces is the interface its class implements, not the first one (#2712).
- A function given as another function type is still equal to itself: `handlers.indexOf(f)` finds it, `h !== f` removes it (#2714).
- That equality holds between the files of a program and across shared libraries too (#2723): a function kept by a library's `on(f)` is found by its `off(f)`.
- **A text made longer by a callback is grown in place**: `words.reduce((s, x) => s + x, "")` copied the text at each step where the program had other callbacks of the
  same type; 40,000 words took 2 seconds and take 2 milliseconds (#2689).
- **A text appended to a module's variable by a function called in a loop grows where it is under `-mm=gc`** (#2722): `function add(x) { log += x; }`, 60,000 calls: 767 ms, now 0.8. Each call copied the text.
- **So does one appended to a field, a static field or an exported variable, and one appended to in a `try`** (#2732): `this.out += x`, `C.log += x`, `try { s += f() } catch {}`,
  60,000 appends: 1026, 985 and 758 ms, now under 1.5. A class or a variable another module of the program reads still copies, and a field an interface or `any` reads.
- **`a.push(f())` where `f` gives `a` another array puts the item into the array read before the call**, as JavaScript does (#2731): it went into the new one. So do `unshift` and
  `splice`, of a variable, a field and a captured variable. Not under `-mm=own`, where the old array is gone by then.
- **`-mm=rc`: `this.out += f()` after a loop that built a long text in `this.out`** (#2738) read the text after it was freed. So did a variable.
- **An array whose last use is a loop that reads it at `a[i % n]` is not freed while the loop runs** (#2735): under `-mm=gc` with `--opt` such a loop could read freed memory and crash.
- **`-mm=rc`: a value read out of a variable that a later part of the expression replaces** (#2730): `log += f()` where `f` writes `log`, `s + (s = g())`, `[s, f()]`. The value read was freed.
- **The length of an array or a text is 64 bits wide in arithmetic on wasm32** (#2725): `a.length * 1000000000` and `a.length + i` wrapped at 32 bits there.
- **A debug wasm program that names a `GpuArray` or `NpuArray` type** (#2739) did not link: the routine that gives one back called the GPU runtime, which wasm has not got.
- **A text joined with a condition is grown in place** (#2708): `s += (s ? "," : "") + x`, `s = s ? s + "," + x : x`, `if (s) s += ","`, `g = g + x` of a module's
  variable or a field, and `reduce((s, x) => (s ? s + "," : "") + x, "")` copied the text at each step; 40,000 pieces took 30 to 180 milliseconds and take one.
- `s + 5` of an `s: string | null` was refused with an internal type, and an undefined one gave `null5`: the text is joined, a null is added as 0,
  an undefined as `NaN` (#2720).
- **`-mm=own`: a closure given as another function type stays the closure it was** (#2715): `const cap = () => k++; run(cap); cap() + 1` with `run(f: () => void)` gave
  nothing for the second call, and giving `cap` as a third type was refused.
- Without the default library `[1, 2].forEach(() => f())` was refused, as were `map`, `filter`, `some` and `every` with a callback that takes no parameters (#2721).
- `-mm=rc` and `-mm=own`: what is made for an array, an object, a rest parameter, a `push` or a constructor is given back where a later part of it
  throws: `[make(), fails()]` lost what `make` gave (#2693).
- `-mm=rc` and `-mm=own`: what an `await` holds is given back where the call it waits for throws: `await f(new C())` lost the `C` (#2694).
- `instanceof` narrows a field and an element as it does a variable: `if (this.shape instanceof Circle) this.shape.radius` was refused (#2691).
- An element of a tuple or an array is narrowed by a test, as a field is: `if (t[1] !== null) t[1][0]` (#2676). A test of `a.b?.c` or `a.b!.c` narrows
  `a.b.c` (#2679).
- **A `for await` left early closes its iterator**, and so does a `for...of` whose body awaits: the `finally` of a
  generator did not run (#2671).
- `Parameters<E[K]>` as the type of a parameter of `f<K extends keyof E>` compiles, and so does any conditional type of
  `E[K]`; `f("add", [1, text])` takes the literal for a tuple (#2673).
- `values[c as "M"]` reads the field `c` names, not always `M` (#2672).
- `(c: string): Parser => (s, i) => cond ? { ok: true, v: c } : { ok: false }` types the arrow by `Parser` when it captures
  too (#2674).
- `Array.isArray(x)` of a `number | [string, number]` tells the tuple, and `JSON.parse(text) as number | [string, number]`
  reads it (#2675, #2677).
- **`-mm=rc`: a `const` given the value of a captured variable holds it** when the variable is given another value
  (`x => { const held = c; c = make(); use(held); }`): it read freed memory. A text did under `-mm=own` too (#2666).
- `const t = h[0]; h[0] = h[1]; t[1]`, where `h` is an array of tuples: `t` keeps the tuple it was given. It read the one
  written into the element after it, under gc and none; a tuple in a field the same (#2660).
- **A text added to through a function is grown in place under `-mm=rc` and `-mm=own`**, as under gc, when nothing else
  holds it: `parts.reduce((s, x) => s + x, "")` and `parts.forEach(x => { s += x; })` copied the whole text for each piece.
  64,000 pieces: 90 ms -> 0.6 (Node 1.9) (#2665). In a program with more than four functions of the type `reduce` is given,
  each step still copies.
- `-mm=own`: `[...map].map(([k, v]) => k + v)` gives the array it made back, with what it holds; `Object.fromEntries(map)`
  too (#2664), and `f([["a" + i, i], ...pairs])` (#2668).
- **`-mm=rc`, `-mm=own`: a variable of a `try`, a `catch` or a `finally` that a closure captures** gives its cell back:
  13 bytes leaked each time the block ran, and on Linux for one declared in front of a typed catch too (#2667). The same of a
  `switch`, left by a case before the one that declares it (#2680).
- `-mm=own`: `const before = text; for (...) text = text + "z"; print(before)` compiles inside a `try` as it does outside
  one (#2669).
- `new Map(otherMap)` and `new Set(otherSet)` compile (#2663).
- `-mm=rc`, `-mm=own`: a `for` at the top level of a program gives back what its variables held; it leaked a value each turn
  (#2685). `-mm=rc`: a generator can yield closures that keep different things, `yield () => a; yield () => b[0];`: releasing
  them crashed or leaked (#2684).
- A function declared in another one reads a `const` declared after it (#2662); in a nested block one, an arrow function too,
  does as well (#2683).
- `anyValue + true` is a text or a number, as in JavaScript: it was NaN, or an error (#2661).
- A static field with a written type whose initializer calls what is declared after it (`static value: number = C.make();
  static make() { ... }`) is set: it stayed 0, and the call did not run (#2656).
- `--emit=jit -mm=own`: the warnings of a file that imports a module not in the JIT cache yet are printed (#2657).
- **`--emit=exe` compiles a program's modules at the same time**, on all hardware threads; `--jobs=<n>` limits it. A
  program of 77 modules: 134 s -> 17; one of 19 modules: 24 s -> 8.4, where one large module sets the limit (`-mm=gc
  --opt --opt_level=3`, Windows, 24 cores). A program of one file takes the same 0.25 s. `-mm=own`, `--obj`, modules
  that import each other and `--emit=dll` are compiled one module after another, as before
  ([compile-time-work.md](compile-time-work.md), section 15).
- An error of the assembler in `inline_asm` fails the build: `--emit=exe`, `dll`, `obj` and `asm` printed it and ended
  with exit code 0 (#2633). `--emit=jit` does not start such a program, and its cache does not keep the module: the next
  run says it again. The same for other errors of LLVM's code generator, such as a constraint that cannot be met. The
  same error text is said once for a module.
- `--jobs` and `--jit-jobs` are at most 1024: from 2^31 on the compiler hung (#2654).
- `--emit=exe` and `--emit=dll` remove the object files they make in the temporary folder, after the link and when the
  build fails: each build left one per module there (#2648). For an Apple target with `--di` those of a finished build
  stay, as the debugger reads the debug information from them.
- A module given as an object (`--emit=obj`, then `--obj=two.obj`) runs its top-level code after that of the modules it
  imports when they are compiled with the program, and before that of those that import it: it ran before them all, and
  read values not made yet (#2649).
- `--emit=jit`: an error in a file that several files of the program import is printed once, not for each of them (#2646).
- A wasm program that starts a thread only in a module it imports, or in an object given with `--obj`, is linked with a
  shared memory under `--opt` too (#2651).
- `--split-dwarf-output=a.dwo`: a module the program imports has a file of its own, `a-one.dwo` for `one.ts`. All of them
  wrote the one file, and only the last one's debug information was left (#2650).
- **An executable that throws, or indexes an array, compiles faster**: what reads an error held in an `any` by key is taken
  from the default library, not compiled again in every program. One `throw`: 1.08 s -> 0.40 (`--emit=exe --opt
  --opt_level=3`, Windows, best of 5). **The default library has to be built again with this version to benefit**; with an
  older one a program compiles as before. The programs measured grow by 0.3 to 1.4% on
  Windows and by up to 3.3% on Linux. `--default-lib-adapters=off` turns it off
  ([compile-time-work.md](compile-time-work.md), section 14).
- Loops over arrays and typed arrays are vectorized in many more forms, and are ahead of Node on most: sums, maximums,
  `Math.max` and clamps, stencils, loops that count down or go two elements at a time, a number made an integer
  (`| 0`, `Math.floor`), `some` and `every`. `o[i] = a[i] + b[i] * r` over Float64Arrays: 78 ms -> 18 (Node 42); the
  sum of an Int32Array: 28 ms -> 4 (Node 30) (#2510-#2531, #2546-#2558). `--mcpu=native` gives them wider vectors
  ([performance.md](performance.md#the-cpu-a-program-is-compiled-for)).
- `a.filter(x => x > 0).map(x => x * 2).reduce((s, x) => s + x, 0)` is one loop with no array made on the way, when the
  functions are arrows of one expression that only read: 14 ms -> 3 (Node 20), and 49 -> 3 under `-mm=none` (#2558).
- **A `Float32Array` element is a `number` where it is read**, as in JavaScript: `f[i]`, `for...of`, the callbacks of
  its methods, `find` and `at`. `f[i] * f[i]` was rounded to single precision. An explicit `f32` keeps the arithmetic in
  floats (#2553, #2560).
- **Two integers of 8 or 16 bits are 32-bit integers to an operator**: `(a[i] + b[i]) >> 1` of bytes no longer wraps
  at 256 (#2546). A `number` of 2^63 or more made an integer wraps modulo 2^32, as in JavaScript (#2532).
- An `any` that holds numbers is not boxed on each pass of a loop, in a local, a field or through a small function:
  `x = x + 1` six million times, 123 ms -> 4 (#2489, #2500-#2504).
- **A value typed `object` is printed, made text, walked and copied as what it holds**, and one of `object | null` is that
  object: `${o}` was an empty line or a crash, and `Object.keys(f()!)` of a `f(): object | null` crashed (#2641). A private
  field of a class of the default library is no key of its objects, nor is a `#field` of any (the `stackFrames` in the
  JSON of an Error), nor copied by `{ ...o }` (#2637).
- An object file given with `--obj` reads the program's objects by key as a module of it does (#2639), and a shared
  library whose functions name a class of the default library can be imported (#2638).
- `throw s.length` compiles: a number of any kind, a character, a function, a symbol or a `number | undefined` can be
  thrown. An integer over 32 bits is caught as the number it is, not as a bigint.
- **A callback that captures something and throws leaks nothing under `-mm=rc` and `-mm=own`**: the functions its exception
  went through gave back nothing they held. A closure over the length of a captured `const` text no longer writes past
  its block (every memory model).
- Under `-mm=rc` and `-mm=own` a local that a function returns on some of its ways out only is given back on the others:
  when a call in the same `try` throws, by a `return` of something else, by the other side of `c ? o : ""`. Each lost it
  every time, as a generator's local was by a call that throws before its `yield` (`-mm=own`) (#2643).
- `o.name += "ab"` in a loop grows the text in place, also through a method and with a call between: 50,000 appends,
  1.3 s -> 1 ms (#2488, #2494).
- A count or a hash kept in a `number` is worked out in an integer while it stays whole and inside 2^53 (#2491,
  #2495); `Math.pow(x, 2)`, `sin`, `cos`, `exp` and `log` are inlined (#2490).
- Regular expressions run on an engine of the library's own in place of `std::regex`: a pattern with groups on a short
  text 101 ns -> 35, a search of 11 KB with no match 95 us -> 19.
- Windows: UTF-8 is the code page of `tslang.exe` and of the programs it makes (#2483). `@dllimport("name")` on a
  function loads the library it names (#2484).
- An `f32`, `f16` or `f64` has the members a number has: `x.toFixed(2)` (#2540). `gpuArray` works in a file that
  launches no kernel itself (#2535). The SmolLM2 example writes a token in 1.7 ms in `f32` and 1.2 in `f16` or Q4_0.
- A kernel that waits at `gpuBarrier` or uses its warp (`gpuShuffleDown`) reads arrays faster in a loop: 1.5 times for a
  matrix * vector product with a warp a row, on NVIDIA (#2539).
- On NVIDIA's GPUs, launches that repeat are replayed as CUDA graphs: a loop of small kernels takes 1 to 2 us a launch,
  not 9, and the SmolLM2 example writes a token in 2.3 ms, not 2.9 ([gpu.md](gpu.md#launches-that-repeat)).
- A string holds its length, in front of its text (#2424): `s.length` is a read, and a parser that asks for it at every
  character takes time with the text's length. A 300 KB text took a lexer 0.7-3.8 s and takes 0-6 ms. The text still
  ends with a zero byte, so a `string` goes to a C function as before.
  **What C gives is another type**: `Ref<char>` is a C string, a pointer to characters. `<string>p` of a pointer makes a
  string, a copy of the text; `Ref(buffer[0])` for a C function to write into is `const p: Ref<char>`, and the C
  function's parameter `Ref<char>`. A pointer cast to `string` only to give it to a C function is still the pointer; one
  kept in a `string` first is a copy, and a warning says so (tslang(20897)). A callback C calls, and a variable C
  writes a pointer into, take `Ref<char>` too (warnings 20898 and 20899); `tsbindgen` writes these types. Modules, and the default library, are to be
  built again with this version: they can't be mixed with older ones.
- A loop over a string (`for (let i = 0; i < s.length; i++) ... s.charCodeAt(i)`) takes time with the text's length, not
  with its square: 100 passes over 100,000 characters took more than 5 s and take 1-40 ms (#2423).
- A number is made text without `sprintf` and `strtod` when it is an integer or a short fraction: 500,000 of them in 9 ms,
  which took 700 ms. One that needs all its digits (`1 / 3`) takes a fifth of the time it took (#2422).
- Under `-mm=gc` the collector runs once in 4 MB of new memory or more, not once in a few hundred kilobytes: a program
  that makes many short-lived objects is 3-6 times as fast, for about 5 MB more memory (#2421).
- Under `-mm=own` a local declared in a `try`, `catch` or `finally` may borrow as one declared outside (#2416), and a
  conditional may mix a call's lent result with any other value: `cond ? t.l : t.get()` (#2417). With
  `--own-fallback=count` such a conditional no longer crashes (#2419).
- Under `-mm=own` a local that borrows may have a second name: `const y = os[0].m; const x = y` (#2414). A method called
  through a local that holds a call's result (`let x = t.get(); x.setA()`) no longer frees what another borrow of `t`
  still reads (#2415).
- A tuple returned by a function of another module may be written: alpha164 refused it as a copy that is used elsewhere
  unless that module was compiled in (#2410).
- Under `-mm=own` a call's result that borrows may be kept in a local of a loop's own local (#2411), and an object that
  borrows what its constructor was given may write its own fields, and those of what it borrows (#2412).
- `tslang.exe`, `tsbindgen.exe` and `TypeScriptRuntime.dll` show their name and version in Windows (Properties, Details),
  which signing them needs: [code signing policy](code-signing.md).
- A file with many object and array literals compiles in time that grows with its size: every literal had the whole file
  read again. 1,400 constant objects: 44 s -> 0.1 s (#2406).
- `console.log` of an object is up to twice as fast (#2405).
- A `var` in a nested function may have the name of a `let`, `const` or class around the function (#2407).
- Under `-mm=rc` a program with a generator, a function that only throws, an abstract member of a class, or a class
  imported from another module gives back the result of every call through a function value, an interface or an
  override. One such function kept them all: `JSON.stringify` of an interface value lost about 1.7 KB a call (#2402).
- `<number>a` of an `any` that holds a number is inlined again, and an `any` made and read back in a loop is no block on
  the heap: 693 ms -> 87 ms under gc (#2403).
- A write to a tuple's element that would be lost is a compile error (#2395). A tuple is a value: `const r = v; r[0] = 2`
  changed `r`'s copy only, and said nothing. Write to the place that holds the tuple, or make a copy that is meant to be
  one: `[...v]`. Tuples a function made, and a `reduce`'s accumulator, are written as before.
- Everyday programs (#1871-#1906): two local `const` arrows that call each other compile (#1871); ``String.raw`a\n${x}` ``
  (#1872); a generator with no type written has `return()` and `throw()`, under gc and rc, when its body has no `try` and
  no `yield*` (#1874); `Number([5])` is 5 and `Number([1, 2])` NaN, not the array's address (#1878); a written type
  argument (`xs.reduce<T | undefined>(...)` in a generic function) is read where it is written (#1879); a static method's
  `this: typeof C` parameter (#1880); a tuple's optional element, named (`[name: string, note?: string]`) or not, may be
  left out, and its length counts only the elements there (#1881, #1882); `Parameters<typeof f>` of a function of one
  parameter is a tuple of one (#1883); `JSON.parse` given to `number[]`, `string[]` or an array of objects (#1886);
  `raw.map(Pt.from)` of a `from(o: { x: number })` (#1887); `counts[k]++` of a key union (#1888); `Capitalize`,
  `Uppercase`, `Lowercase` and `Uncapitalize` of a union (#1889); `<number>` of a `number | null` (#1890); `BigInt("0x1f")`,
  `BigInt("0b101")`, `BigInt("0o7")` (#1900); and these are errors now, as in JavaScript and tsc: a `var` of a name its
  block declares by `let`, `const` or `class` (#1904), `"use strict"` in a function with non-simple parameters (#1905),
  two parameters of one name (#1906).
- Everyday programs (#1850-#1868): `for (const k in Dir)` of an enum lists its names (#1850);
  `[{ name: "a" }, {}, { name: "b" }]` keeps `name` optional through the last element, which read undefined (#1851); an
  `any` holding undefined given for a `string | number | null | undefined` is undefined, not the text "undefined"
  (#1852); a local function that spreads a call of itself (`[...f(n - 1), n]`) compiles (#1853); `Number("0b101")` is 5
  and `Number("0o17")` 15, and `+"text"` is read at run time as `Number(text)` is (#1854); `+true` is 1 (#1855);
  `acc?.[k]` of an `any` accumulator compiles (`any | T` is any, #1858); `f({ x = 2, y = 3 } = {})` (#1859); a class's
  static blocks run after its static field initializers (`static d = { level: 2 }; static { C.d.level = 3; }` crashed,
  #1860); a class expression is given for `new (x: number) => T` (#1861); `const a: Array<[string, number]> = [...]`
  (#1863); `T | undefined` of an optional T is that optional: `Record<string, number | undefined>` read every value as
  undefined and a `Box<number | undefined>` ran out of memory (#1865); `throw last` of an `unknown` (#1866); the value
  of `yield*`, the delegate's return value, under gc and rc (#1868).
- Array loop nests are fast again: a nest over arrays that do not overlap runs a copy that knows it. Since arrays are
  references, the data of two arrays could be the same memory as far as the optimizer knew, so matmul's `c[i][j] +=
  a[i][k] * b[k][j]` checked `c` against `b` around every row and wrote the row back on every `k`. Before the nest, the
  first and last address each array's accesses reach are compared; when the arrays written overlap none of the others,
  the copy runs, otherwise the nest as written (`matmul(a, a, a)` gives what it did). The loop around a growing write
  `c[i] = ...` is versioned with it, once for the nest. nbench matmul (20x): 239 ms -> 166 ms, 11-19's speed (#1845).
- A linked list of any length is freed: the release of an object whose class has a field of its own type walks down the
  chain in a loop. 20,000 nodes overflowed the stack under `-mm=own`, one call for each node (#1844).
- Compile time of programs with many classes is linear again: the member tables looked each class's symbols up by
  walking the module. MLIR generation of 4,000 classes with interfaces: 12.0 s -> 1.8 s (#1846).
- `setTimeout`, `setInterval`, `clearTimeout` and `clearInterval`: the callbacks run after `main` returns, in the order
  they are due (then the order they were set), the program sleeping until each is due (#1824). A timer's id is a number,
  not Node's Timeout object. Not under `-mm=own`, where it throws. `const id = setInterval(() => { ... clearInterval(id);
  }, 5)` compiles: a local read by a function in its own initializer, a call of a declared function, is declared first
  ("can't resolve name: id").
- `Number.isNaN("x")` / `Number.isFinite("5")` of an `any` are false, as in JavaScript: the value was converted to a
  number first (#1822).
- `pair([1, 2])` of a `pair<T>(p: [T, T])` (#1826) and `a.reduce<[number[], number[]]>(f, [[], []])` (#1832) compile and
  run; they crashed.
- `["10", "10"].map(parseInt)` compiles: a function whose optional parameter is an integer takes the number index there
  (#1827). A radix out of 2-36 reads no number: 0, where Node gives NaN (tslang's parseInt returns an int).
- `Object.keys`, `for...in` and `JSON.stringify` of an object literal list integer-like keys first, ascending (#1835).
- `typeof v == "number"` of a `boolean | s32 | undefined` narrows to its s32: it was read as a number's bits, so
  `Object.fromEntries` of such pairs gave 5e-324 in JSON (#1836).
- `+m` and `m * 2` of a class with `valueOf()` use it, as JavaScript converts an object (#1837).
- `users.filter((u): u is User & { email: string } => !!u.email)` compiles: the intersection keeps User's optional
  `email` (#1833). `(m as any) > 300` of a class with a `valueOf` uses it (#1837). `acc.concat(x)` of an `x: any`
  that holds an array takes its elements (#1840).
- `JSON.stringify([1, () => 1])` compiles (#1829); `Object.fromEntries([["a", 1], ["c", true]])` too (#1836);
  `Array.from(gen(xs, x => ...))` of a generic generator no longer fails with "redefinition of symbol" (#1838);
  `a.concat(x)` of an `x` that may be an array (a union with one, or an `any`) takes its elements when it is one.
- An `any[]` is given as a `number[]` (or another `T[]`): each element is read as T, checked at run time (#1840).
- `const r: Repo<X> = new MemRepo()` of a `class MemRepo<T> implements Repo<T>` makes a `MemRepo<X>`; it was made for T's
  constraint and refused ("method signature not matching", #1839).
- Library: `toUpperCase` / `toLowerCase` map Latin-1, Latin Extended-A, Greek and Cyrillic (`"straße"` is `"STRASSE"`,
  #1825); `join` and a Set's `toString` of functions (#1828); `JSON.stringify(v, ["a", "b"])` (#1830); `toLocaleString()`
  of a number with en-US grouping and options (#1831); `performance.now()` (#1834); `flat(Infinity)` and `flat(depth)`
  (#1823); `[NaN].includes(NaN)` is true (#1841).
- An object literal given to an interface has a place for each optional field it leaves out: `const t: Todo = { id: 1 }`
  then `t.done ??= false` or `t.due = "mon"` writes the field, as in JavaScript. It threw "the object has no place for
  the optional field" (#1798, #1799). So does a literal given as an argument, returned, or pushed into an array of the
  interface (`todos.push({ id: 2, title: "b" })`), whose fields are now of the interface's types too. A field not set is
  not there: `"done" in t`, `Object.keys(t)`, `for...in` and `JSON.stringify` leave it out. Differences from Node: an
  optional field that holds `undefined` is left out too, even one written as `{ done: undefined }`; a literal made as
  another type first (`const m: I = made`) still has no place. A literal a `map` callback returns as an element of an
  interface array (`const ps: P[] = a.map(x => ({ x }))`) has its places too (#1819).
- `x == "abc"` of a `string | number | null | undefined` failed to compile, "excessively deep" (#1816); a boolean member
  and a string compare as numbers there, as in JavaScript (`false == "0"`), and so do a boolean and a string anywhere
  else: `b == "0"` of a `false` was false (#1820).
- `ap.inner = { v: 5 }` through an `any`, of an interface of fields only, gives an object of those fields (a copy); it
  threw "an object literal has no vtable" (#1818). An `any` holding undefined given as `string | undefined` (or any
  `T | undefined`) is undefined; it was the text "undefined", a number's 0.
- Everyday programs, compared with Node (3):
  - `const back: Order = JSON.parse(text)` of an interface of fields only gives an object of those fields, each read from the
    parsed object by name (a copy); it threw "no vtable for interface" (#1804). Not under -mm=own.
  - A function's overloads: `pick("abc")` of `pick(x: string): string` and `pick(x: number): number` is a string, not the
    implementation's `string | number` (#1811). `Promise.any` (#1813). `o.hasOwnProperty(k)` and
    `Object.prototype.hasOwnProperty.call(o, k)` (#1803).
  - `c.tags ??= []` of an optional field the object has, then `c.tags.push(...)`, pushed to a copy (#1798).
  - `Array(9).fill(" ")` given as a `Cell[]` of a literal union (#1797); `Array.from({ length: n }, (_, j) => j === 0 ? 1 : 0)`
    as a `number[]` (#1807); `[null, undefined, "abc", 1.5]` (#1809); `found?.join()` of a `[number, number] | null` and
    of a `match()` result (#1808); `fmt(...args)` of a tuple shorter than the parameters (#1814).
  - A recursive `flat(x)` of an `Array.isArray`-narrowed `unknown` crashed: an `any`'s array given as an `unknown[]` is
    an array of boxes now (#1802). `(a as Record<string, unknown>)[k]` of an `unknown` (#1812).
  - A generic class with `swap(): Pair<B, A>` and a generic method `map<C>()` redefined its `..rtti` (#1810); a field
    `legs = 4` of a class implementing `legs?: number` is a number (#1815).
  - With the default library of the next release: `parseInt("0x1F")` reads hex, `JSON.stringify(-0)` is `0` (#1801); an
    undefined field is left out of `JSON.stringify` (#1805); integer-like keys of an object come first, ascending (#1806).
- A module compiled into an object of its own (`--emit=obj`, as a CMake build does) runs its top-level code after that of
  the modules it imports, whichever order the objects are linked in, as the JIT and `--emit=exe` run them. Linked before
  them, `const n = w.length` read an import's `w` not made yet: 0, or null. Optimized builds hid it where the values
  folded into constants.
- Everyday programs, compared with Node (2):
  - The elements of an array literal: `[{ age: 3 }, {}]` is an array of `{ age?: number }`, so `{}`'s `age` is undefined (it
    read null) and the first given for `{ age?: number }` keeps its 3 (#1774, #1776); `[{ u: 12.5 }, { u: 3 }]` is of one
    shape with a number field, and `[[1], [2, [3]]]` an array of `(s32 | s32[])[]`, not unions no typed array was given
    (#1778, #1785, #1786).
  - `for (const i in arr)` gives strings, `"0"`, `"1"`, as JavaScript does: `i + 1` was 1, and `i === "1"` false (#1792).
  - `a.with(i, v)` (#1784); `a.flat(2)` of a number literal (#1783); `m?.join()` of a `string[] | null` failed to compile (#1788);
    `p.split("=") as [string, string]` is a tuple of the first elements (#1791); `new Set("banana")` is a set of its characters
    (#1780).
  - `T extends { length: number }` takes a string or an array (#1789); `type Ctor<T = {}> = ...` named with no arguments takes
    its defaults, which made the mixin pattern work (#1779); `String(x)` of a value typed by a class with no `toString`, an
    abstract base, calls its subclass's, found at run time, else gives "[object Object]" (not -mm=own) (#1775).
  - A class with constructor overloads given for `{ new (): T }` (`createInstance(Person)`) is made by its constructor
    of no parameters, not the first declared with its argument missing; T is the class, not `any` (#1795).
  - An array literal of objects given as an array of an interface (`const lines = [{ unit: 12.5, qty: 2 }]; sum(lines)`
    of `sum(l: Line[])`) is an array of the interface over the same objects; an integer field the interface expects as
    `number` is typed `number`, as a single object's is (#1786). Not under -mm=own, which refuses it.
  - USER RULINGS of 2026-12-18, with the default library of the same release:
    - `JSON.parse` gives an `any`, read by name: `JSON.parse(t).a`, `.b[2]` (#1782). `JsonValue.parse` gives the `JsonValue`
      it gave before (and is the one to use under -mm=own).
    - `for (const c of s)`, `[...s]`, `Array.from(s)` and `new Set(s)` walk a string's characters, not its UTF-8 bytes;
      `length` and `s[i]` stay bytes (#1777). `const b: char[] = [...s]`, and a generator under -mm=own, keep bytes.
    - A method that a class of the same file overrides, with no return type written, returns a `number`: `area() {
      return 0; }` of a Shape whose Circle returns `Math.PI * r * r` cut the circle's area to 3 (#1781).
    - `push`, `pop`, `sort` and the other methods that change an array work on an `any` that holds one (#1773).
    - `Object.freeze` of an object of fixed fields freezes it: `Object.isFrozen` is true, and in a program that freezes
      one, a write to a frozen object's field throws a TypeError (#1787).
- A function with a generic tag (`` id`text` ``) and a call of an `any` (`f(x => x)` with `f: any`) failed to compile now and
  then, with no message: the call's arguments were taken for the tag's strings.
- The Visual Studio build customization ([docs/VisualStudio/CustomTool](VisualStudio/CustomTool/README.md)) has today's
  options (memory model, entry point, exports, tsconfig.json, ...), puts tslang's errors in the Error List with their
  place and `tslang(N)`, and links tslang's runtime into an executable or a DLL.
- tslang's errors and warnings end with their number, `[tslang(20123)]`, and the VS Code extension shows them as
  `tslang(20123)`, apart from the `ts(N)` of VS Code's own checker. A parser message keeps tsc's number (`tslang(1005)`).
  The numbers are listed in [diagnostic-codes.md](diagnostic-codes.md).
- `let x = b ? 1.25 : 2.1` is a `number`, as `let x = 1.25` is, and `let s = b ? "a" : "b"` a `string`: with no type written, a
  variable was held to the values it starts as, and `x += 0.5` was an error. A number that a written type does not name is an
  error: `let x: 0 | 4 = 0; x = 3` stored 3 (#1763).
- Everyday programs, compared with Node:
  - `a.map(f)`, `a.filter(f)`, `a.join()`, `s.toUpperCase()`, `n.toFixed(2)` and the other methods of an array, a string or a
    number that read it, called on an `any` that holds one: "the value called is not a function". An object of a class that has
    a method of the name calls its own; `push` and the other methods that change an array are still not reached (#1749).
  - Two `any` compared with `===`: an object literal is itself only, not one with the same fields (#1746). `typeof a === typeof
    b` compares JavaScript's names, as `typeof a === "number"` does (#1747); `typeof a !== typeof b || ...` crashed (#1745).
  - `JSON.stringify` of a union with interfaces in it, `(A | B)[]`, `(A | number)[]`, compiles (#1744).
  - `R<T, never>` given where `R<T, E>` is expected, the `Ok`/`Err` of a Result type: a module verification error (#1755).
  - A callback of `E[K]` (`on<K extends keyof E>(k: K, h: (e: E[K]) => void)`) when two keys' values have the same fields: the
    compiler took the type for no generic one (#1758).
  - A generic class: `new Map<K, V>()` as a field of a class whose type parameters are K and V (#1753); a static method whose
    type parameter is named as the class's (#1754); a callback that returns the class again, `flatMap` (#1759); a private
    constructor called by the class, which was not called (#1760); a private field read in an arrow of a method whose
    parameter has its name (#1752).
  - `new C()` of a private or protected constructor from outside the class is an error; the object was made and its
    constructor not called (#1764).
  - A recursive `const` arrow with no value (#1750), or written with `as` (#1751); a parameter property made from an earlier
    parameter, `private cells = new Array<string>(rows)` (#1756; under -mm=own a default made by a constructor that may
    throw failed to compile); a generator with no type whose `yield` is given a value, `const x: number = yield t` (#1757).
  - `-mm=rc`: an arrow of no value whose parameter is destructured, `({ user }) => print(user)`, gave back its names after its
    return, which never ran (#1770).
- `-mm=own`: `JSON.stringify` of an interface value writes the object it holds, with the default library of the same release; it
  threw a TypeError. An object literal made in another module still throws: its type is not known (#1740).
- A null interface value in an `any` is null: `x === null` was false, and its `typeof` "interface" (#1742).
- `o["name"]` reaches a private or protected member, as in TypeScript; `o.name` and `o["#name"]` stay errors. `JSON.stringify`
  of an object of a class with such a field compiles, and writes the field as JavaScript does (#1739).
- `process.argv()` under the JIT gives the script and its own arguments, as `main(argc, argv)` and an executable get them: it
  gave tslang's whole command line, so `tslang --opt chat.ts` took `--opt` for the first argument. It needs the default
  library of the same release (#1737).
- **A language model on the NPU and the GPU**: [SmolLM2-135M](how/examples/npu-chat/README.md), a chat model of 135
  million weights read from its Hugging Face files (`.safetensors` and `tokenizer.json`), runs in TypeScript alone on an
  Intel NPU in `f16` (#1641) and on an NVIDIA, AMD or Intel GPU in `f32` (#1733). On a Core Ultra 9 285K and an RTX 5080 it
  writes a token in 2.9 ms on the GPU, 17 ms on the NPU, 37 ms on the integrated GPU and 54 to 58 ms on one CPU thread.
- NPU: arrays that stay in the NPU's memory between calls, `NpuArray` (`npuArray(w)`, `npuRead`, `npuFree`): a model's
  weights are not copied at each call, which took a token of the chat model from 37-40 ms to 22-23 ms (#1660).
  `npuWrite(d, a, at, from, count)` writes a part of one, as a model's keys and values grow by a token (#1724, #1725). A
  group of calls repeated in a loop goes to its graph at once (#1666). Element-wise calls on arrays of 4096 elements or
  more are laid out in rows of 512, which the NPU's compiler makes faster graphs of: `a[i] * b[i] + 1` of 1,000,000
  elements takes 0.7 ms instead of 5.85 (#1729) ([npu.md](npu.md)).
- GPU: `gpuWrite` writes a part of a `GpuArray`, and the arrays a `gpuBatch` holds are copied back first (#1726). A
  `gpuMatMul` in a `for...of` loop gives no warning about the compiler's own names (#1732).
- `{ neg: a => -a }` in a `Record<string, (...args: number[]) => number>` gives `a` a number: it was the whole array, and the
  result garbage. `(a, b) => a + b` and `(a, ...others) => ...` are taken for such a type everywhere (#1683).
- `return { next: () => ({ value: c++, done: false }) }` from a function that returns an `Iterator<number>` compiles: the
  arrows in a returned object take their results from the declared type (#1681).
- `class C implements Iterable<T>` with a `[Symbol.iterator]()` compiles (#1682), and so does a generator or an iterable
  spread inside `&&`, `||` or `?:` (#1686).
- `Object.keys`, `values` and `entries` take an element of a dictionary, `Object.keys(graph[name])` (#1680). `Number(null)` is
  0 and `Number(undefined)` is NaN (#1684).
- `const n = queue.shift()!; order.push(n);` and then `n` again: it read another value, or the compiler crashed (#1698).
- An optional field an object was not given is no key of it: `Object.keys`, `values`, `entries`, `for...in` and `in` leave it
  out (#1696), and `Object.assign(target, change)` of a `Partial<T>` keeps what the target has: it was set to 0 (#1688). A
  field `x: T | undefined` that holds undefined is left out too: the type does not tell the two apart.
- `a === b` of a `number | string` and a `number | string | undefined` crashed the compiler (#1695).
- A string given for a parameter of several numbers (`x: long | int`) is an error: it was read as a number (#1687).
- `xs.map(String)`, `.map(Number)`, `.filter(Boolean)` compile (#1690); `for (const k in graph[name])` of a dictionary's element
  (#1699); `[...(some ? [["a", 1]] : []), ["b", 2]]` given as `[string, number][]` (#1697); an `any` cast to a union with an
  interface in it (#1700).
- `x.constructor.name` is the name of the object's actual class, and `x.constructor === B` asks whether B is that class (#1691).
  Each class has two more texts in its member table, so a library built by an earlier compiler has to be built again.
- `-mm=rc`: an object read through `any` after one of its methods was taken as a value (`const f = a.f`) threw (#1703).
- `(a: A) => String(a)` with no declared result compiles (#1704), and so does a rest parameter typed `Array<T>` (#1705).
- `x instanceof C` of an `unknown` asks what it holds; it was always false (#1708). `catch (e: unknown)` compiles (#1709).
- An `any` that holds an array of integers (`[1, 2]`) cast to `number[]` is converted; its elements were garbage (#1710). The
  result is a copy then: a change of it is not seen through the `any`.
- `const m = e.m` of an `any` in a block at the top level, and `catch ({ message })` there, compile (#1711).
- A `const` function that calls itself (`const g = (n: number): number => n ? g(n - 1) : 0`) can be called from other
  functions in a file with top-level code again; a build of 15 December could, later ones could not (#1715).
- `{ id, ...(t ? { tags: t } : {}) }` and `...(t && { tags: t })`: a field of some of the choices is optional (#1714).
- A `Record`'s or index signature's values: tuples are made as tuples (#1713), `d.a.b`, `d.a?.b`, `delete d.a.b` and
  `"b" in d.a` work where `d.a` is a `Record` too (#1716, #1720), and `counts[k]++` compiles (#1719).
- `++`, unary `+` and `Number()` of a number that is undefined give NaN, not 1 and 0 (#1722).
- Arrows in an object literal in a static method or a static field's initializer take no extra parameter (#1717, #1721).
- `ap({ add: a => a * 2 })` of an `ap` declared further down that takes an interface gave garbage (#1723).
- `s.match(re)` and `s.matchAll(re)` give a match with `index`, `input` and `groups`, as `RegExp.exec` gives its `index` (#1706; with the next default library).
  It is an array of strings as before: `m[1]`, `m.length`, loops, patterns, `m.map(f)`, `m || []`, and a `string[]` made of it where one is expected. Of a global `match`, `index` is -1.
- `Array.isArray(x) ? x.map(f) : 0` of an `unknown` or an `any` threw "called is not a function". The methods that change the array (`x.push(v)`, `x.sort()`) change the one
  `x` holds; what `sort`, `reverse` and `fill` give is a copy of it. `x.length = n` drops the elements past n. `x as any[]` of an array of numbers or strings crashed when read:
  it is a new array now, so what is pushed to it is not in `x` (#1707). Not under `-mm=own`.
- `structuredClone(x)` of objects, arrays, tuples, `Map`, `Set`, `Date` and `Record`s. Refused of a class's object, a function and an `any`; a value that holds itself is copied without an end (#1718).
- `xs.reduce((a, b) => a + b, 0)` over fractions gives their sum: the 0 made the result an integer, with no warning. A type
  parameter known from an integer literal alone is a `number` where the callback gives one (#1672).
- `typeof cb === "function"` and `typeof s === "string"` are false for a null `cb` or `s`, and `typeof s === "object"` is true:
  a null function passed the test and was called (#1673).
- `"" + a[0]` of `[[1], ["a"]]`, a value of one of two array types, is its own text: it crashed (#1676). An element that is null
  or undefined is empty text in an array's text, as in JavaScript (#1674).
- `r[0] = v` in a static method of a generic class with an indexer compiles wherever the class is first used (#1677).
- A file-level variable of a script named as a C function the default library uses (`const log: string[] = []`, `floor`,
  `exp`, `time`) is the program's own: it was taken for the function (#1668).
- `K extends number` takes what `.length` gives, and an `f32` (`maxBy(words, w => w.length)`): it was refused (#1669).
- An interface value's keys are read and written through an `any` (`Reflect.set(x, "n", 5)`) also when an imported getter
  returns a generic class the program makes no instance of: they were reported as not known (#1654).
- An array of functions given to a function type that takes an array of itself (`type Fn = (xs: Fn[]) => number`, `f([f, g])`)
  compiles (#1665).
- `for (const k in x)` and `Object.keys(x)` of an interface value give the keys of the object it holds, those the interface does
  not name too (#1663); so does an interface value in an `any`. `-mm=own` refuses them, as it does for `any`.
- A type alias may hold an array or a dictionary of itself: `type J = string | number | J[]`, and
  `type Json = string | number | boolean | null | Json[] | { [k: string]: Json }` with the default library (#1616). `Array<J>`,
  `ReadonlyArray<J>`, `readonly J[]` and `Record<string, J>` too. An inner array is the array it was given, so a write to it is
  seen through both. An alias that holds itself in a tuple (`type P = [number, P]`), and two that hold each other's arrays, stay
  an error.
- After `if (typeof x == "string" || typeof x == "number") return`, `x` is neither: it was narrowed by the last test only.
- An object literal given to `number | P` (P an interface or an object type) is typed by P all the way in (#1662).
- `-mm=own`: a tuple made in a branch of `?:` of a parameter (`c ? [s + "!", "k" + s] : [s + "?", s]`) freed the parameter
  twice (#1661).
- A `GpuArray<T> | null` (an `NpuArray | null` too) compared with null (`h.a === null`) was never null; and `-mm=own` takes a call's result stored in a
  field of that type (#1659).
- A program that only reads a dictionary a declared function or getter gives back (`declare function f(): { [k: string]: string }`)
  compiles (#1654).
- `print` of a `number[] | null`, and of a union with a dictionary in it (`string | { [k: string]: string }`).
- An optional member of an interface set to `undefined` reads as `undefined` whatever its type is, for an object literal as for
  a class; a number read as `0`, with no error. One the object was made without can be set to `undefined` too, and `"n" in o`
  says whether the object was given one; it was always true (#1649).
- `() => x!` returns a `number` for an `x: number | undefined` (#1651).
- `const f: Function = () => {}` at the top of a module, and a `Function` as a `(...a: any[]) => void` (#1652). A callback that
  returns nothing gives `undefined` where `any` is expected; it gave whatever was in memory.
- `return c ? ["ok", s] : ["err", n]` of a union of tuples under `-mm=own` (#1655). Under `-mm=rc` a tuple made in a branch of a
  `?:` held freed memory when an element was made there too (`s + "!"`).
- A tuple whose elements have names, `[x: number, y: string]`, has a `length`, and is iterated, indexed and spread as any
  other tuple (#1650). The names stay readable as fields, `p.x`, which TypeScript refuses.
- `new Promise(executor)` is refused with a message that says what to write instead (#1653).
- A union of tuples (`["ok", string] | ["err", number]`, `[string, number] | number[]`) is read by element, length and pattern,
  and `x[0] === "ok"` or `switch (x[0])` narrows it (#1642). All members of a union that share a tag's value are kept when it is
  tested; only the first was, with no error.
- `const { kind, ...rest } = shape` of a union gives `rest` the fields its member has; it was empty, with no error.
- `f().catch(g)` and `f().finally(g)` of a rejected promise call `g`, as do `Promise.reject(e).catch(g)` and a `.then(h)` before
  them; the exception went on past them (#1640).
- A template's texts as written, `strings.raw`, in a tag whose parameter is a `TemplateStringsArray` (#1617).
- An interface can declare an inherited field again with a narrower type (`interface X extends P { a: number }`), and
  `{ a: string } & { [k: string]: string }` and `string | { [k: string]: string }` take an object literal (#1595).
- `print` and `console.log` can be given as a callback: `items.forEach(console.log)` (#1639).
- An array in an `any` is read as an array after `Array.isArray` whatever its elements are (#1646).
- `delete o.name` and `o.name = undefined` of an interface's optional string or object leave it `undefined`; it was the text
  "undefined".
- `task.run === undefined` of an optional method works under `-mm=own` (#1620); a returned arrow takes the type its function
  declares; `"b" in c` sees accessors; `keyof typeof` a constant object; `console.log` of a dictionary.
- `typeof x === "object"` is true of an array, a class's instance, an interface and null too, as in JavaScript, and narrows a
  union to those members. An `any` or an `unknown` tested so, or with `Array.isArray`, is still read by key (#1629).
- A function equals itself, so a listener is found in an array or a `Set` and can be removed; `===` of two functions was
  always false. Two closures made by the same expression that capture nothing are one function (#1644).
- A method copied by a spread written first (`{ ...counter, n: 5 }`) is called with the new object as `this`; elsewhere in the
  literal it keeps the old one's, with a warning (#1619). A method written after the spread is the one the object has.
- `V extends T` of a generic is checked with its own `T`, not its caller's (#1645).
- `[k, v] as const` is a tuple, which a `Map` can be made of (#1633); `yield [k, v]` gives a declared `Generator<[K, V]>` its pair.
- A `Set`, a `Map` and a string can be given for an `Iterable<T>` (#1632).
- `o.x?.y?.z` of an `any` (#1637), `Object.keys(x) as (keyof T)[]` (#1638), `Object.fromEntries` of arrays of two values (#1634).
- `text.replace(pattern, m => ...)` and `replaceAll`, with a default library that has them (#1635).
- A literal field of a tagged union is read as what every member has for it: `if (r.ok)` runs the right branch and `names[u.kind]`
  reads the right member. It was the first member's literal, with no error (#1604).
- `(lists[key] ??= []).push(x)` pushes into the list that is kept; it was a copy (#1605).
- `!""` is true when written as a constant.
- `xs.filter(isString)` with a type predicate is a `string[]` (#1607).
- A `const` arrow of the module can be called by an arrow inside it (#1608).
- `Object.entries(o)` of an object gives `[string, T]` pairs, which can be destructured; `Object.fromEntries` takes a `Map`
  and an iterator too (#1609, #1612).
- `xs.reduce<Record<string, T>>(f, {})`, and `xs.reduce(reducer, { count: 0, log: [] })` with a named reducer (#1610, #1611).
- Keys that are symbols are left out of `Object.keys`, `for...in` and `JSON.stringify` (#1613), and
  `sym in o` finds one declared in the module (#1622).
- `x instanceof Array` is `Array.isArray(x)` (#1614).
- An object without an optional method of its interface (`run?(x: number): number`) can be given for it; the method reads as
  `undefined` (#1615).
- `Array(3)` is `new Array(3)`, and `new Array(2).fill("z")` is a `string[]` (#1624).
- `console.log` makes text of its arguments when all of them are evaluated (#1618).
- `f({ props: { c: 1 } })` where a constraint says `c` is a `number` (#1594).
- An object, or an element of an array of objects, can be asserted to a union of object types: `o as Shape`. It is the member
  whose required fields it has (#1597).
- An arrow function can be the default of a destructured option whose type is an interface: `{ format = (x) => ... }: Options`
  (#1598).
- `{ ...record, [key]: value }` of a `Record<string, T>` is a `Record<string, T>`, as in the usual `reduce` (#1599).
- A mapped type can name itself for its members: `DeepPartial<T>`, `DeepReadonly<T>`. A mapped type of a primitive is the
  primitive, and optional members stay optional (#1600).
- `[E.A, E.B]` and `Object.values(E)` are arrays of the enum E, whose elements index a `Record<E, T>` (#1601).
- `pick(o, ["a", "b"])` and `pick(o, "a", "b")` of `K extends keyof T`: K is `"a" | "b"`, and `r[k] = o[k]` can be written to a
  `const r = {} as Pick<T, K>` (#1602).
- A method of an object literal given for an optional member is called: `const r: { run?: () => void } = { run() { ... } }` threw
  "a function that is not there is called", and so did some arrow functions under `-mm=own` (#1585).
- The type of a method read from an interface, a type literal or a class (`P["m"]`, `{ [K in keyof P]: P[K] }`, `Pick<P, "m">`,
  `Omit`) is a function without `this`. One given for it read the object as its first argument (#1586).
- A member that an interface and another type of an intersection have is of both types: `P & { a: number }` (#1587).
- An asserted literal may lack required members, at any depth: `{ x: 1 } as { x: number, y: number }`. They are empty: 0, `""`,
  `false` or null. Not a method of an interface (#1588).
- Any array can be given for `unknown[]`, and an array of arrays for `any[]` (a copy, as of other arrays for `any[]`) (#1589).
- A type parameter is inferred through `Readonly<T>` and other mapped types of `keyof T`, and types the arrow functions in the
  argument by its constraint (#1590).
- `{} as T` compiles when `T` has an optional member too. That member is undefined; the others have no value yet: 0, `""`,
  `false` or null. It was `field can't be found in tuple '[]'` (#1581).
- A member that several types of an intersection have is of the intersection of its types: `{ a: string } & { a: "q" }` has an
  `a` of `"q"`, and `{ a: "a" } & { a: never }` one of `never`. The first type was taken. A mapped type keeps its members of
  type `never`, as TypeScript does, unless they are optional. A mapped type of an array (`{ [K in keyof T]: ... }`, T an
  array) is an array, and a key of a type with an index signature (`{ [s: string]: number }["any"]`) is its value's type (#1582).
- Two modules can export the same names. Everything a file with an `import` or an `export` declares is now named with its
  module in the program (`m1_<hash of its path>.name`); messages, uncaught exceptions and stack traces show the name
  alone. It was `redefinition of symbol`, and on Linux a program's private function could replace a shared library's
  (#1577, #1579). What this changes:
  - C or C++ that calls an exported function by name needs `@dllexport` on it (or `@dllname("name")`), which keeps the
    name as written. `main`, `declare`d names and files without `import` or `export` keep theirs.
  - A source with a hand-written `.d.ts` beside it (`lib.ts` and `lib.d.ts`) keeps its names too: what uses it binds the
    names written there.
  - The hash is of the file's full path. Compile a program again with the new `.d.ts` after building a library from
    another folder.
- `import { a }` makes only `a` visible. After a bare `import "./m"` every name of `m` is, after the file's own names and
  those it imports by name (#1577).
- A generic's type arguments are read where they are written: `Map<string, L>` in a namespace, with `L` of that namespace,
  was `can't find type by name: L` (#1577).
- `const { C } = M` outside a function takes a class out of a namespace or a module, for `new C()` and `extends C`. It was
  `failed to legalize operation 'ts.ClassRef'` (#1577).
- `import { x } from "a"` in `a.ts` is the package `a`, not the file itself (#1577).
- A type named through a namespace (`N.V`) of a `@value` class is its value, as `V` is in the namespace. A function that
  returned one crashed its importer (#1577).
- A type alias of object types can name itself: `type Tree = { v: number, kids: Tree[] }`, `type Expr = { t: "num", v:
  number } | { t: "add", l: Expr, r: Expr }`, also generic, through another alias, and exported. Its object types are
  interfaces. It was `circularly references itself`, which an alias with no object type on the way (`type J = string |
  J[]`) still is (#1556).
- A module's own names are its own where a module it imports, directly or through another, declares them too, exported or
  not. It was `redefinition of symbol`, or the other module's declaration was used (#1542).
- `Promise.allSettled([f(1), g()])` and `Promise.allSettled(xs.map(f))` give `{ status: "rejected", reason }` for a promise
  that is rejected; the call threw. Promises put in an array before the call still throw where they are made (#1555).
- A method's rest parameter can begin at another parameter than its base's or its interface's (`on(a: any, ...r: any[])`
  for `on(...r: any[])`, and the other way): each call through the other makes an array of its own (#1536).
- `for...in`, `Object.keys` and `JSON.stringify` work on a value that is one of several object shapes, as an element of
  `[{ a: 1 }, { b: "x" }]` is (#1569).
- A mapped type over a type parameter (`{ [P in K]?: V }`) can be a parameter's type, an array's element too, and its `?`
  and `-?` are read (#1562).
- A string literal of one character given to a `char` is that character; it was a byte of the string's address. Any other
  string is an error (#1574).
- A function, or a method, that calls itself as the value of an arrow in its body (`t.kids.forEach(k => walk(k))`)
  compiles; a method needs its return type only where it returns a value. `pop`, `shift` and `push` can be called on an
  array literal (#1576).
- `-mm=own`: an `any` narrowed to a number can be made a string (`${i}`) (#1573).
- An object a function returns is changed itself, not a copy, by a function that takes its integer field as a `number`,
  also where the returning function is declared first or is an arrow (`const make = () => ({ n: 2 })`). It was copied,
  with the "Cloned object is used" warning (#1518).
- An integer can be given where a generic's constraint says `number`: `test(2)` for `M extends number`, `test({ n: 2 })`
  for `M extends { n: number }`. It is a `number` there, and the function changes the object it is given, not a copy
  (#1516). An array of integers is still refused for `M extends number[]`.
- A callback's untyped parameter takes its type from a constraint that names another type parameter (`M extends { c: (x:
  T) => void }`) (#1515).
- An object, or one of a class that does not say `implements`, can be given where a generic's constraint is an interface
  it has the members of: `test({ n: 2.5 })` for `M extends H` of `interface H { n: number }`. A conditional type `T extends
  H ? A : B` compares them the same way. It was `not all generic types can be identified` (#1513).
- A callback's parameter typed only by its default takes its type from a generic's constraint: `(max = 3) => ...` given
  for `M extends { c: (max: number) => void }` has a `number`, and is no longer refused. A default is also accepted where
  the type is a union of literals (`(max = 3) => ...` for `(max: 1 | 2) => void`) (#1506).
- A function with an optional parameter, or one with a default, can be given where the type's parameter is required
  (`(max = 3) => ...` for `(max: number) => void`), in a generic's constraint too. It was `can't assign ... argument #1
  does not match` (#1506).
- An arrow in an object literal given to a generic call (`test({ c: (n: number) => n })` of a `test<M>(m: M)`) reads its
  own arguments. Each parameter read the argument before its own: a wrong value with no error, a crash with an optional
  parameter, or `'ts.ParamOpt' op operand #0 must be any optional type` with a default (#1503).
- `any` can be given where the type is a union of classes (`function f(a: any): L | R { return a; }`): `instanceof`
  tells which one it holds, and an object of neither throws. It failed with the cast's internal error (#1522).
- A literal type and its own type are the literal, as in TypeScript: `keyof T & string`, `"x" & string`, `(1 | 2) &
  number`. Nothing could store or print a value of one (#1523).
- `o[k]` is read and written for `K extends keyof T & string` and `K extends Extract<keyof T, string>`, as for `K extends
  keyof T` (#1524).
- An arrow with an expression body whose value is a call returning `never` (`() => fail()`, `() => Promise.reject(e)`)
  compiles, as the same `return` in braces does. It failed with `can't find return variable` (#1500).
- With `--strict-null-checks=false`, `null` can be given to a union of classes, object types, strings or arrays
  (`let v: A | B | null = null`). It failed with the cast's internal error (#1501).
- A function with an optional parameter, or one with a default, can be given where the type has a rest parameter
  (`(ctx, max = 3) => ...` for `(ctx: number, ...args: number[]) => void`): an argument not given is `undefined`, or the
  default. A default's parameter is a `number` where the type given to the function says so (#1502).
- A callback whose parameter takes a wider type than it is given is accepted, as in TypeScript: `(a: any) => ...`, `(a:
  unknown) => ...` or `(a: string | null) => ...` for `(s: string) => void`, `(a: string) => ...` for `(s: "a" | "b") =>
  void`, also in an object literal's field. It was `can't assign ... argument #1 does not match` (#1526).
- So is one that takes an interface where it is given a class that has its members, or an object type with fewer fields.
  A class's method that takes a wider type, or fewer parameters, implements an interface's property of a function type
  (`on(a: any)` for `on: (s: string) => void`); it was `method signature not matching` (#1527).
- A function with a rest parameter is accepted for a type with fixed parameters: `(...r: any[]) => ...` for `(a: string, b:
  number) => void` (#1530). Given for a type that takes an array, the function, or a method, silently had that array as its
  rest array; the array is now the rest array's only element (#1531).
- A method with fixed parameters called through a rest parameter of its base or interface (`on(a: any)` for `on(...r: any[])`)
  is given the arguments; its first parameter silently had the whole array. A rest parameter that begins at another
  parameter than the base's is an error (#1532). An optional parameter of a function given for `(...r: any[]) => void` is
  `undefined` where no argument is given; it was read past the array's end (#1537).
- `pop` and `shift` are `T | undefined`, as in TypeScript: `undefined` of an empty array, where a number array gave `0` and
  a string array an empty string. `while ((x = a.pop()) !== undefined)` ends. Where a `T` is asked for, the result is taken as
  one without a `!`, as any `T | undefined` is. Under `-mm=own`, a function popped and called whose result is kept needs the
  `!`, `keep.push(makers.pop()!())` (#1545).
- `typeof x === "number"` is true of a number of any type, and `typeof x === "string"` of a character: an `any` or `unknown`
  holding `5` was no number. So is `switch (typeof x) { case "number": }`. `typeof x` itself still names the type the value is
  held as, `s32`, and `typeof x == "s32"` works as before. And `switch (typeof x)` narrows `x` in its cases, and
  a variable narrowed in a case of any `switch` can be assigned there (#1553).
- An array made by `map` for a declared type is right: `const p: [string, number][] = keys.map((k): [string, number] => ...)`
  compiled and read garbage, as `new Map(keys.map(...))` did (#1568). A callback that does not say what it returns returns an
  element of the array asked for, `const r: [string, number][] = keys.map(k => [k, k.length])` (#1557).
- NPU: [a small transformer](how/examples/npu-adder/README.md) that adds numbers, trained in TypeScript on the CPU and run
  on the NPU as one graph of 6 `npuRun` calls (#1565). A batch of more than 1024 matrices that are both batches, as
  attention's products are, is compiled for a part and run in parts: the adder's graph for 1000 sequences compiled in 6
  seconds instead of 28 minutes (#1571). An input's reshapes, transposes and slices are made as it is copied in, and a graph
  is cut where an operation of two arrays takes a view of something computed, since the NPU's driver compiles some of
  those wrong (#1580, #1584, #1593); `test/npu` has a random checker of such graphs against the CPU (#1627).
- NPU: `npuLaunch(kernel, n, ...args)` runs an element-wise `@kernel` on the NPU as one graph (#1464), as `gpuLaunch` runs
  it on a GPU: its `if`s and `?:` become selects, and its locals and the functions it calls are inlined (#1498). It may
  read its neighbours (`x[i - 1]`, a window of the input) and compare its index (#1472), read strides (`x[2 * i + 1]`) and
  gathers (`x[idx[i]]`, `table[idx[i] * 4 + k]`, `col[start[i] + k]`; #1483, #1492, #1510, #1529, #1539), use its index as
  a value (`i % w`, `Math.floor(i / w)`; #1520), and run loops whose bounds are known when it compiles or are a parameter
  (#1485, #1535). Its `int`s stay exact, through `if`s and loops too (#1534). NPU calls written one after another run as one
  graph, each result going to the next call without leaving the NPU (#1465) ([npu.md](npu.md)).
- `let e = E.B` is of the type `E`, so it can index a `Record<E, T>` (#1566). A value of a string enum has a string's members,
  and `typeof` of a value of an enum is that of its number or string; it was empty.
- `JSON.stringify` of an array of an object and other kinds, `[1, { d: "x" }]` (#1559); not of objects of different shapes yet.
- An object can be indexed, read and written, by a variable of a union of its keys: `next[s]` of a `Record<State, State>`
  (#1554), an interface by its `keyof`. An object typed by an enum, `Record<E, T>` or `{ [K in E]: T }`, has a field for each
  of its values; it had none, and what was read of it was empty.
- `Object.keys`, `Object.values` and `Object.entries` of an enum, in JavaScript's order (#1560).
- A character of a string held in an `any` or `unknown` is a string there: `const o: any = s[0]; o == "a"` was false (#1558).
- A program's function named as one of libc's (`read`, `open`) no longer takes its place in a Linux executable built without
  `--opt`, which crashed before `main` (#1561). An exported one still does.
- `c == null`, `c == undefined` and their `!=` compile for an optional `any` (`c?: any`), and one given a value that is
  undefined is `=== undefined` (#1538). `null` can be given for an optional `unknown`.
- Two characters of a string joined, `s[0] + s[1]`, are a string; their codes were added (#1540). A character has a string's
  members: `s[0].toUpperCase()`, `s[0].length` (#1541).
- A variable that is assigned later, a field or an element that began as a character of a string is a string: after
  `let t = s[0]`, `t += "z"` left one garbage character (#1547). A `char[]` is written as one: `const b: char[] = [...s]`.
- `{ ...defaults, ...options }` keeps the default of an option that is not given; it was `undefined` (#1552). One given as
  `undefined` keeps it too. `-mm=own` refuses it for strings and arrays, as it does `{ n: o.name ?? "d" }`.
- An object of number keys, `{ [n: number]: T }` or `Record<number, T>` (not yet a generic interface), is a dictionary: it can be
  indexed by a variable (#1551). An array given for a dictionary is an error; the program crashed.
- A callback with no parameters given where some are expected gives the call its result's type: `map(() => [1, 2])` made
  `any`s (#1550). An untyped callback can be given through `?.`, `a?.forEach(x => ...)` (#1546); an arrow's body is what its
  declared result says, `(): [number, string] => [1, "x"]` (#1548); `String(null)`, `"" + null` and a `null` in a template
  compile (#1549).
- A constructor's parameter property may have a default value that reads the parameters before it
  (`constructor(public x: number, public z = x + 1)`). It failed with `can't resolve name: x` (#1494).
- A class field's initializer reads the names around the class, not the constructor's parameters (`p = x` of
  `constructor(x: string)` read the parameter). A constructor's parameter properties are assigned before the field
  initializers run, as TypeScript emits them (`w = this.x * 2` written before `constructor(public x: number)`) (#1487).
- `x && [1] || [2]`, `x || [1]` and other `&&`/`||` giving an array literal compile. A name narrowed by a test (here in
  the cast of the result to a string) no longer owns a copy, which a later `return` gave back outside its region
  (#1488).
- `return undefined;` in a function declared `void` (or `Promise<void>`, returning `Promise.resolve()`) compiles (#1489).
- `const v = f()` of an `f` that returns nothing, or only throws, makes `v` undefined, as in TypeScript; reading it was
  `can't resolve name`. `for (k in f())` of such a call runs the call and never the body (#1490).
- A string given to a `let` of a union of literals of mixed kinds (`"a" | 0`) is the error `type 'string' is not
  assignable to type '"a" | 0'`, not the cast's internal one (#1491).
- An endless loop with no side effects (`while (true) { c++; }`) runs forever, as in JavaScript. Functions were
  `mustprogress`, under which LLVM compiled such a loop to a trap that stopped the program at once (#1484).
- A class method's written `this: T` naming another type than its class is what its body (and its parameters' default
  values) see `this` as. A base class or an interface the class implements casts the receiver at entry; for an
  unrelated type the method compiles, and a call on an instance is refused, as tsc's TS2684 (#1469).
- A variable declared without a type whose object literal holds a literal with accessors reading the variable
  (`const a = { b: { get foo(): string { return a.foo; } }, foo: '' }`) compiles: the outer literal is the tuple of its
  fields, the inner literal's field its own type (#1475).
- A variable declared without a type whose initializer is an object literal with methods or accessors reading the
  variable (`const counter = { n: 0, inc() { counter.n++; return counter.n; } }`, `const a = { prop: 42, get self() {
  return a; } }`, also checked by `satisfies`) compiles, in a function and at the top level of a module. It failed with
  `can't resolve name` (#1468).
- A program that fails for its own reason no longer also reports an error from a type guard's narrowing that is not made
  (`isOf<A, object>(x)` of an `x: object`) (#1473).
- A local declared without a type whose initializer is a recursive arrow or function expression with its signature
  written (`const f = (n: number): number => n <= 0 ? 0 : n + f(n - 1)` inside a function) compiles. It failed with
  `can't resolve name: f` (#1468).
- A program that fails for its own reason no longer also reports `can't find type by name: T` at a generic whose
  constraint names a later type parameter (`<V extends T, T>`, as the default library's `__is` is declared) (#1470).
- A type parameter's default may name the type parameters before it (`<T = number, R = Resp<T>>`), with type arguments
  given or not (#1466).
- A module's top-level `await` of an object literal, a parenthesized value or an array literal (`const foo = await { bar: 42 }`)
  compiles. The parser's reparse of top-level awaits never ran (#1467).
- An assertion function with a type (`asserts n is T`) called in the top-level code narrows what follows it, as in a
  function. The compiler crashed, or reported `operation's operand is unlinked`, because the narrowed name of the module's
  discovery pass outlived that pass (#1461).
- A generic method of a generic interface whose result names the interface again with the method's type parameter
  (`groupBy<K>(...): Query<Grouping<K, T>>`) compiles at once. It took 70 s and 2 GB to report TS2589 for a program
  TypeScript accepts (#1462).
- Array destructuring assignment from an array literal, as a statement (`[a, b, c] = [b, c, a]`, `[f, g] = [g, f + g]`,
  `[x, y] = [y, new C()]`), reads every value first and then stores each target, with no array or tuple between them
  (USER RULING on #1455, after the two-target swap of #1458). Values the targets hold move between them as exchanges,
  and a value of no target is evaluated before any store, in the order written. Under `-mm=own` these forms used to be
  refused (`'a' borrows an element`) and now compile. Forms that cannot be done this way keep the old path: a target whose
  place reads another target (`[i, xs[i]]`), a hole, a default, a spread, or an owning value read through a target
  (`a.next`).

- GPU under `-mm=rc` and `-mm=own`: launches, `gpuBatch`, `gpuMatMul`, `GpuArray` and the other GPU builtins work under
  both, as under gc (#1387, #1389, #1426, #1433, #1449, #1456, #1459). Under rc a kernel may change which object a field
  holds, and the copy back counts it (#1416, #1422), and a `GpuArray`'s GPU memory is given back with its last reference
  (#1393). Under own a launch lends the kernel its arguments, and the copy back checks that each object still has one
  owner. Own runs on Linux too (#1478), and on Intel's integrated GPUs and AMD's RX 7900 XTX (#1481) ([gpu.md](gpu.md)).
- **The NPU**: `npuMatMul` multiplies `f16` matrices on an NPU, such as the Intel AI Boost in Core Ultra processors,
  through Level Zero's graph extension, with no OpenVINO or other SDK (#1355). `npuRun` runs an arrow on it as one graph:
  matrix products and batches of them, element-wise operations, 1-D, 2-D and 3-D convolutions and pooling, batch and layer
  normalization, softmax and reductions over several axes, with several results (#1356, #1368, #1370), and comparisons,
  `&&`, `||`, `!` and `?:` (#1464). It takes `Float16Array`s (#1376) and runs under `-mm=rc` (#1380) and `-mm=own` (#1426).
  On a 285K, `f16` products of 4096³ run at 2.2 TFLOPS ([npu.md](npu.md)).
- GPU: under `-mm=own`, `gpuMap`'s function and `gpuFold`'s value may return objects of a class (#1448), as under
  gc and rc: the CPU makes the objects, the new array (or the fold's value) owns them, and the kernels copy each
  value's fields into one. A combine that picks one of its two arguments with `?:` is refused, as in any own code:
  make a new object of the picked one's fields.

- `--emit=exe` leaves out more unused methods (#1451, after #1339):
  - **Methods sharing a name with another class's.** A method called on one class's objects is no longer kept in
    every class that has a method of that name. A call now keeps the method only in its receiver's class, the classes
    that class extends, the classes that extend it, and a class whose objects the program assigns to a variable of
    the receiver's class without extending it (`const m: Motion = new Body()`, where the two classes have the same
    members).
  - **Accessors.** A getter or setter is dropped when nothing reads or writes its property, as methods already were.
    A property that is read keeps its setter as well, and the reverse.

- A program's class named as a class of the default library (`class Map<K, V>`, `class TypedArray<T>`,
  `class ErrorEvent`) is an error: "class 'Map' is a class of the default library, which a program's class cannot be
  named as: give it another name" (#1417). The program and the library declare their classes in one namespace: a
  generic one of the program's was dropped for the library's without a word (`new` then refused the program's
  arguments), and a non-generic one was merged with the library's declaration. The same names in a namespace of the
  program's (`namespace Mine { export class Map<K, V> ... }`) are its own classes, beside the library's.

- `-mm=own`: a generator that assigns its own parameter (`function* gen(c: S) { ... c = new S(); ... }`) is refused,
  as a function whose closure captures an assigned parameter is: "'c' is a captured parameter and cannot be assigned
  under -mm=own: its value is the caller's" (#1358). The generator's state borrows the caller's value, and the
  assignment freed it, so the caller freed it a second time (a crash, or a silent double free), and the new value was
  never freed. `--own-fallback=count` refuses it too.

- `-mm=rc`: a method read through an interface, or an interface property's function, stored into a field of the object
  the interface shows (`const o: IG = d; d.keep = o.get`) holds that object weakly, as a class's method stored into its
  own object does. It was a cycle: the object was never freed (847 MB after 200000 rounds; 46 MB now). Stored into
  another object's field it still holds its own.

- An object literal written with integer values is also the same object, not a copy, where it reaches a type with
  `number` fields through a function that returns it (`const c = make(); hurt(c)`, `hurt(make())`), an array of that
  type it is pushed into (`units.push(d)` of `units: Unit[]`), a field of that type it is assigned to (`s.lead = e`), or
  an alias (`const g = f; hurt(g)`) (#1316). Each of these used to copy it with the "Cloned object is used" warning, so
  the change made through the other holder was lost.

- `-mm=own --own-fallback=count` counts a parameter a closure captures and that is then assigned, in the function or by
  the closure (`const g = () => c.x; c = new C(2)`), as `-mm=rc` counts it: the variable takes a count of the caller's
  value on entry, the assignment gives it back, and the variable frees what it holds last. Where the closure escapes,
  the callers hand the value over, as before, and that count is the variable's. A string parameter captured and
  assigned is still an error.
- `-mm=own --own-fallback=count` counts an object literal that holds only what its function does not own, as `-mm=rc`
  counts it: the argument of a generic arrow kept in a typed `const` (`const f: <p>(a: p) => W<p> = (a) => ({ a })`), and
  a spread of a parameter whose type is a value tuple (`return { ...fields }` of a `Partial<Todo>`). The literal's box
  takes a count of each field, given back when the box is freed. A temporary literal holding a new value and read
  inside a `?:` (`c ? (<[N, string]>[mk(i), "x"])[0] : null`) is still an error.
- -mm=own: a `for (let i ...)` variable the loop body assigns (or that holds an object), passed on by a closure made in
  the body to a closure that leaves it (`const mk = () => { handlers.push(() => i); }`), is now an error, as capturing it
  directly was. Every such closure saw the loop's last value (`6 6 6` where JavaScript gives `1 3 5`).
- `-mm=own --own-fallback=count` counts what an escaping closure captures by copy as `-mm=rc` counts it: a `const`
  used again after the closure captured it (`const s = mk(); k.cb = () => s.n; print(s.n)`), and a parameter or `this`
  captured into a closure that escapes (`return () => c.x`). So is a variable an escaping closure shares with its
  function (`let n = 1; handlers.push(() => n); n = 2`, two closures sharing it, a nested closure assigning it): each
  closure's box holds a count of the variable's cell. A parameter both captured and returned, and a `for (let i ...)`
  variable the loop body assigns, are still errors.
- -mm=own: a closure made by a parameter's default value (`f = () => a`) leaked its box on every call; it is now given
  back when the function returns.
- `-mm=own --own-fallback=count` counts the method values `-mm=own` refuses as `-mm=rc` counts them: a class object's
  (`h.f = v.get; h.g = v.get`, `const f = v.get; keep.push(v)`) and one read through an interface (`c = ig.get`,
  `return o.fn`). The method value holds its object as an extra owner, through the object's type tag. And `-mm=rc` no
  longer runs a function read out of an interface's function-typed property (`o.fn` of `{ fn: () => number }`, filled by
  a class method) on a freed object: the bound value takes the tag of what the interface shows.

- `-mm=own` too: an object literal written with integer values and given for a type with `number` fields is the same
  object there, not a copy (#1316): `const a = { hp: 100, x: 0 }; hurt(a)` prints 70 under own as under the other
  models. As for a class object, a holder that keeps the object moves it, so the variable read after `keeper.keep(a)` is a
  use after a move (`--own-fallback=count` counts it).

- `--emit=exe` leaves out of a program the methods no call names (#1339). An object kept in an array, a `Map` or a global
  kept its class's vtable, which named every method, so every method of the class was linked, with all it calls (in a
  binding, most of the C library). An executable built from source is now taken as the whole program: a method no module
  calls through a vtable leaves its class's vtable, and when no other module calls it directly either, it and what it
  calls are not linked. A class something holds as `any` keeps its methods (its member table names them), as does a class
  extending one the program does not define (the default library's, a `@cpp` binding's) and a generic class's instance.
  Not with `--obj` or a shared library loaded, whose calls the compiler does not see. `--whole-program=false` keeps every
  method; `--whole-program` does the same for `--emit=llvm` or `--emit=obj` of a file that imports no `.ts` module.
- An object literal written with integer values and given for a type with `number` fields is now the same object
  there, not a copy: `const a = { hp: 100, x: 0 }; hurt(a)` of `hurt(u: Unit)`, `Unit`'s fields `number`, sees `hurt`'s
  change in `a` (#1316). A literal declared into an untyped `const` or `let` looks at where its variable is given in the
  function (or the file): a call's argument (a function, a method, a function value declared after it) or a typed
  variable. A field that type expects as `number` is typed `number` in the literal. Its other integer fields, and a plain
  `let i = 0`, stay `s32`. A literal given for such a type in ways the compiler does not see (stored first, returned) is
  still copied, with the "Cloned object is used" warning.
- A GPU kernel takes an array of an object type (`ps: { x: number, y: number }[]`), object types in its fields too: the
  kernel has each object's fields by value, and a launch copies them in and back into the same objects, so the program's
  other references see what the kernel wrote. `gpuMap` to objects works the same way (its results are new objects).
  It was an error asking for a named tuple since object types became references (object-literal references, stage 5;
  [docs](gpu.md)). One object of an object type is still given as a named tuple.
- `-mm=own` gives object types as references too, as gc, rc and none do (object-literal references, stage 4): a value of an
  object type is one object, owned once. Giving it to a second holder moves it, as a class instance's, and an interface or
  a wider object type made of it is a view of it. Where a second holder would need a copy own cannot prove away (an object
  read out of an `any` or out of another global, a conversion to another layout), the object is copied, with the
  "Cloned object is used" warning. A literal whose methods use the function's variables is given as the same object
  there too, no longer refused ([design](superpowers/specs/2026-12-11-object-literal-references-design.md))
- Every object literal is an object now (gc, rc and none), as in JavaScript: `const o = { a: 1 }` is one object that
  every alias, array element, field and `any` refers to, so `o === o` is true, a write through an alias is seen through
  `o`, and `o` is found as a `Map` or `Set` key (#1205). Before, a literal without methods was a value (a tuple), copied
  wherever it went. Still values: a literal given for a tuple, a class or an interface type, the iterator result
  `{ value, done }`, and everything under `-mm=own` (until stage 4, below). A literal keeps `s32` integer
  fields, so given for a type with `number` fields it is a copy, said with a "Cloned object is used" warning: give
  `a: 1 as number`, or the type, to share it.
- An object literal with methods (`{ x: i, y: i + 1, len() { return this.x + this.y; } }`) given for an object type or
  an interface whose fields are numbers is the same object there: its integer fields are `number`s, as TypeScript infers
  them, and a method matches the type's whatever its `this`. It was copied into the type's layout, and its methods read
  the copy with the literal's own (`len()` returned wrong values, #1257); a cast to such an interface was an error ("field
  'count' of the object is 's32' but interface 'Counter' declares 'number'"). A literal without methods keeps `s32`
  integer fields.
- A value of an object type (`{ x: number }`, `type P = { ... }`) is an object, as in JavaScript, under `-mm=gc`, `-mm=rc`
  and `-mm=none`: every variable, element, field or argument that holds it refers to the same one, so a change through
  one is seen through the others, and `===` compares identity (#1205, #1206). It was a value copied on every assignment:
  `const r = q; r.x = 5` left `q.x` as it was, and `q === q` was an error. A literal given such a type is made as the
  object; an object given for a type whose fields are a leading prefix of its own is the same object, and one of
  another layout is copied, with a warning. Written tuples (`[x: number]`) and an iterator's `{ value, done }` stay
  values; an untyped literal (`const o = { a: 1 }`) stays one until a later stage ([design](superpowers/specs/2026-12-11-object-literal-references-design.md))
- wasm objects have the `tail-call` feature (Wasm 3.0): a call right before its function's return is a `return_call`, so the
  stack does not grow by it ([wasm](wasm.md)). `-mattr=-tail-call` leaves it out.
- A class can be given for a constructor type whose result is an interface, and `new` makes one through it:
  `function make(c: new (s: number) => Shape, s: number) { return new c(s); }` called as `make(Sq, 3)` was an error
  ("'new' on a value of type ... is not supported: it is not a class", #1195). The value is a function made for the
  class; a class value, a conditional of classes or an array literal of them given for the type is still an error.
- `arguments.length` is the number of the parameters less one for each optional parameter that is `undefined`, given so or left out: `h(1, undefined)` of `h(a, b?)` is 1, called by its name or through a function value alike (it was 2 by name and 1 through a value, #1199). A function reading `arguments` no longer takes a hidden count of its arguments.
- -mm=own sees a program whole: in a program's own module (`--emit=exe`, or the module the JIT runs) an exported constructor that stores its parameter, or a function that returns a field of one, needs no `@keeps` or `@lends` - no other module calls it (a library still needs them). A program built by one `tslang --emit=exe -mm=own main.ts` compiles the `.ts` modules it imports first and uses their facts, as `--own-facts` would, and a class no module of it extends from another needs no `@final`: `const i = this.inner; const a = this.area(); return i.x + a` counts nothing. Not with `--obj`, `--lib`, `--own-facts`, a shared library or an import cycle, and not under the JIT's cache.
- -mm=own no longer moves the release of a field's old value to the end of the function (the deferred release): a local that still uses the old value after this function gives the field a fresh value, once (`let q = a; q = q.next; a.next = null; print(q.i)`), is counted instead, with a warning, and the old value lives until the local's last use. The same programs build and print the same. A value read through a `WeakRef` there (`const o = w.deref(); h.node = null; print(o.v)`) is an error again: nothing owns it to count.
- -mm=own: a reference the compiler counts on its own warns where it is made: a borrow used after a call that may free it or after an overwrite (`const first = items[0]; new Taker(items); print(first.v)`), a borrow merged with a value that owns (`c ? first : new Item(1)`), and a `let` declared without a value given a borrow. The program is built as before; `--nowarn` hides the warning. The note names the call or the overwrite and the use after it
- `-mm=own --own-report` lists, as a remark at each place, what the compiler does there without a warning that costs at run time or changes how long a value lives: a reference it counts, a string or `any` it copies, a value it makes immortal. The generated code is the same with or without it ([own-memory-model.md](own-memory-model.md#code-for-one-memory-model))
- -mm=own: a local that owns what it was made with and is then given a global's value (`let k = new K(); k = G`) reads the global's objects too: `const n = k.arr[0]; G.swapIn(); print(n.x)` counts `n` across the call, as `let k = G` does (it read freed memory). With `--own-fallback=count`, the same for a counted value given to such a local, and a value counted for a call that keeps it is counted for every call that keeps it: both copies of a call in a `finally`, and one in a `try` inside it (the other copy freed it). A closure that borrows a parameter the function gives to a call that keeps it, run after that call, is an error, as it was for a local (`const f = () => p.x; keep(p); f()` read freed memory); with the flag the captured value is counted and held until the function returns, for a local too. A lent value given to a keeping call got one count too many and leaked
- `gpuMatMul` runs about 10 times faster on Intel GPUs: on a Core Ultra 9 285K's integrated GPU, `float` products of 1024³ and 2048³ went from 0.01-0.02 to 0.11-0.13 TFLOPS. The 64 x 64 tiles spilled 10 to 12 KB of registers a thread to memory: in tslang's subgroups of 16 lanes, each value of a lane takes two of a thread's 128 registers, and Intel's compiler loaded the shared memory of a step's 16 products all ahead. The tiles now run in subgroups of 8 and unroll that loop 2 times on Intel's GPUs; NVIDIA and AMD are unchanged ([gpu.md](gpu.md))
- `gpuMatMul`'s full 64 x 64 tiles copy each step of `a` and `b` to shared memory first, laid out the way the threads read them, so no form reads a matrix across its rows from global memory. On the RTX 5080, `float` at 4096³: a·bᵀ went from 13.4 to 30.7 TFLOPS, a·b from 18.9 to 34.9 and aᵀ·b from 26.8 to 33.0, in the range of cuBLAS's 27 to 42; at 1024³ a·bᵀ went from 10.2 to 26.1. The tiles are written in LLVM IR by `generate.py` now, which takes half a second instead of linalg's four minutes. `number`s and small batches are unchanged; the RX 7900 XTX has not been timed yet ([gpu.md](gpu.md))
- A VS Code extension, [`editors/vscode`](../editors/vscode/README.md), shows tslang's errors and warnings while you type (s32 literals, strict nullability, `-mm=own`'s ownership errors): it runs `tslang --emit=check -` on the open file's unsaved text, with the options of the nearest `tsconfig.json` and its own `tslang.args`, and a note under an error shows as its related information. It has no dependencies and no build step: copy the folder to VS Code's extensions, or package it with `vsce`
- `gpuMatMul` of few rows (`m` under 64, and 16 at most or `n` 4096 at most: one input or a small batch through a layer) has a kernel of its own, 4 to 20 times faster. On the RTX 5080, `float` a·b of 1 x 4096 x 4096 takes 0.061 ms instead of 0.69, 32 x 1024² 0.023 instead of 0.18, and 32 x 4096² 0.31 instead of 1.2; on the RX 7900 XTX 0.066, 0.048 and 0.37 instead of 1.13, 0.17 and 1.26. The tiles gave such a product only `ceil(n / 64)` blocks, each summing all of `k` alone. In the new kernel a block's threads split `k`, then add their parts up in shared memory in a fixed order, so the result is the same every run. ([gpu.md](gpu.md))
- `--emit=check` reports the errors and warnings a build would and writes nothing, for an editor to run on save ([running](running.md#checking-a-file-without-building-it)). `--emit=mlir` stops before `-mm=own`'s ownership passes and missed their errors. The build tasks of a project `tslang --new` writes put tslang's errors in VS Code's Problems panel: their problem matcher was the Microsoft compiler's, `file(line,col)`, which none matched
- An error is shown once, at its cause. A variable whose initializer has an error of its own (`let a: string = 5`, an unknown name, a call with the wrong arguments) no longer adds "Can't resolve variable 'a' type", and a class's member that is not there (`c.nope`) is one error, "can't resolve property/field/base 'nope' of class 'C'": "Class member 'nope' can't be found" and "Can't resolve property 'nope' of type C" followed it
- A string returned from a function that returns a number (`function g(): number { return "s"; }`), or a number or boolean where it returns a string, is an error, as the assignment of one to the other has been since #798 (TS2322). It compiled, converting the value: `"s"` became NaN. Methods and an arrow's body (`(): number => "s"`) too
- `gpuMatMul` of floats is faster on AMD GPUs. On the RX 7900 XTX at 4096³, a·b went from 11-14 to 18-20 TFLOPS, aᵀ·b from 17 to 19-20 and a·bᵀ from 7.5 to 9. That makes up for the 10-20% that a·b and aᵀ·b had lost in the change below. The kernels now ask for at most 4 waves per SIMD (a·b) or 6 (the others). LLVM had kept their registers few enough for 7 waves, and with fewer registers to choose from it pairs fewer multiply-adds into RDNA's two-at-once `v_dual_fmac`.
- `gpuMatMul` is faster. On the RTX 5080, `float` a·b at 4096³ went from 12.6 to 18.7 TFLOPS, aᵀ·b from 16.9 to 26.9 and a·bᵀ from 8.9 to 13.4. Sizes that don't fill the 64 x 64 tiles gained most: 1000³ went from 1.3 to 8.5 TFLOPS, and a 1 x 4096 x 4096 product from 2.6 to 0.7 ms. On the RX 7900 XTX, a·bᵀ about doubled and small batches run 4 to 6 times faster, but a·b and aᵀ·b of full tiles are 10 to 20% slower. Three changes:
  - The steps of `k` past the last 16 no longer spill registers.
  - Rows that start 16-byte aligned are read in 16-byte loads.
  - A tile at the matrix's edge is a loop of its own, with its loads clamped to the matrix.

  Intel GPUs' arrays are now 64-byte aligned, as CUDA's and HIP's already were.
- An exception out of an awaited expression is caught by a `try` around the `await` (`try { await f(); } catch (e) { ... }`), on every target and in every memory model. The expression runs as a task of the async runtime, outlined into a function of its own, and what it threw ended that task, not the awaiting function: the program stopped (std::terminate, or "Awaited async operand is in error state"), or with `--opt` the throw was lost and the code after the `await` ran. The task now catches it and throws it again after the `await`, so a `finally` runs and an outer `catch` gets it as for any throw. An await inside another's awaited expression (`await f(await g())`) runs in that one's task. Under `-mm=own` a caught object thrown again moves out of the catch variable, through an `await` and in `catch (x) { throw x; }` written out: it stopped the program ("-mm=own cannot copy an 'any' that holds an object"), the throw copying the variable it was emptying. So does a caught object kept in a variable and thrown later (`try { try { f(); } catch (x) { e = x; } if (failed) throw e; } catch (e2) { ... }`), which stopped the same way: a `catch` around the throw went on to the variable's release, so the throw moved its value on some paths only; the throw now empties the variable. An object thrown through a `finally` that yields or awaits, or out of a call in such a `try`, runs too (it was a compile error, "thrown through a finally block that yields is not supported"): the finally keeps it in such a variable. And `[t, this.e] = [this.e, t]` of an `any` field holding an object hands the value over, as for any other type, where it stopped the program. The same shapes written out in a generator run as well (`let e: any; try { f(); } catch (x) { e = x; } yield 1; throw e;`, and `throw f` of a generator's own `any` variable): a generator's catch variable is a local of its `next()` now, not a field of the generator, so `e = x` moves it, and the throw takes what the variable holds where nothing reads it afterwards. A catch variable read by a closure of its clause (`catch (x) { const read = () => x.code; read(); }`) reads what was caught in the default memory model too (it read something else: "Can't cast from any type"), and under `-mm=rc` and `-mm=own` it is released once where a `try` is around the clause's (it was released twice, a crash on wasm). Under `-mm=rc` a closure that reads or writes a generator's variable (`function* g() { let text = ...; const read = () => text.length; ... }`) borrows it: the variable is a field of the generator, and the closure released it as a cell of the heap when it went (a bad free on wasm32, unnoticed natively). Such a closure must not be called after its generator is gone. An object literal whose methods read the generator's variable, and a generator made in the generator, borrow it the same way (they still released it as a cell). Under `-mm=own` all three now compile where they were an error ("captured by a closure, but -mm=own cannot tell who owns its value here"), and stay in their generator: called, kept in one of the generator's variables, or given to a function that does not keep them. Stored anywhere else, given to something that keeps it, yielded or returned, such a value is an error ("cannot leave the generator"). With `--own-fallback=count` that is a warning, and the value is left to do what it does under `-mm=rc`. And under `-mm=rc` a `var` of a string, an array or an object declared in a block of a generator (a catch clause, a `try`, a loop's body) keeps its value over a `yield`: it read null after one. Also fixed on the way: an async generator's `yield await f()` (or `const v = await f()` between its yields) of a value that owns heap memory compiles under `-mm=rc` and `-mm=own` ("operand #0 does not dominate this use")
- **Emscripten** (`wasm32-pc-emscripten`) has a default library of its own, the whole library as on Linux: the C++ wrappers (strings, `RegExp` on `std::regex`, dates, `process`) built with `em++`, and a single-thread async runtime. A program linked with `em++` (`-fwasm-exceptions`) or by tslang itself (`--emit=exe`) needs no JavaScript host and no C stand-ins for `stdio_write`, `boundedCopy`, `tslang_os_result_copy_to`, `regexp_*` or `mlirAsyncRuntime*`. tslang's own link takes Emscripten's libc++ and the standalone C library with memory growth, ahead of libc, so the time functions work and the heap grows (a standalone program had 128 KB). The default library's Linux OS layer declares `snprintf` and `setlocale` with C's results and `convertInteger` as its declaration has it, which wasm-ld made traps. A `main(argc, argv)` is named `__main_argc_argv`, the name Emscripten's C runtime calls, and a `printf` declared without a result gets C's `int`, as `puts` and `time` do. Built by the default library's `scripts/build_emscripten.*`; `node tslang/test/wasm/run_tests.mjs --triple=emscripten` runs the test corpus under Node's WASI (GitHub #1144 item 3c)
- Large arrays start at places of their own in a memory page on Linux too (rc, own and none, an executable and the JIT): mimalloc, which is a Linux program's `malloc`, gave every block of 64 KiB or more the same offset in a page, so a loop over several such arrays in step could run about 3 times slower, depending on where they landed (the #1144 particle benchmark's `f32[]` under `-mm=none`: 106-117 ms, now 32) (GitHub #1153)
- Under `-mm=own` a module that exports a function taking a typed array (`export function scale(a: Float32Array, n: int)`) compiles with `--emit=obj` and `--emit=llvm`: the default library's `copyWithin`, `fill`, `reverse` and `sort`, which return `this`, did not say so in their signatures, which a caller in another module goes by (TSLANG 267)
- A `Float16Array` runs under the JIT in every memory model: the conversions to and from half precision were found under `-mm=gc` alone ("Symbols not found: [ __truncdfhf2 ]")
- `--fast-reductions` (off by default) lets a floating-point sum or product in a loop (`s += x[i] * y[i]`, `p *= a[i]`, `s -= a[i]`) be added in another order, so the loop is vectorized: the numeric benchmark's dot takes about 0.75x as long, as with `--fast-math`. Its result may differ in the last bits from the order the program wrote, between CPUs, and between `--emit=jit` and an executable. Nothing else changes: a product summed keeps its order, and no other floating-point code gets `--fast-math`'s contraction, reciprocals or approximate functions. Without it a sum keeps JavaScript's left-to-right order and stays scalar (GitHub #1144)
- An object literal pushed into an array of its shape (`ps.push({ x: i, bump() { this.x += 10; } })` of a `{ x: number, bump(): void }[]`, `unshift` too) is made as that shape, as one assigned to an element is: made on its own, its `x` was the s32 of `i`, and its method read and wrote an s32 in the element's `number` (`bump()` made `1` into `1.0000000000000022`) (TSLANG 268)
- A GPU program builds with `--emit=exe` and `--emit=obj` again (Windows, a tslang with the AMD backend): the Windows linker options of a program's entry were copied into the AMD kernels' object, whose writer stopped the compiler with "invalid llvm.linker.options" (TSLANG 271)
- `gpuMatMul` multiplies matrices on the GPU, `float` or `number`, with `transposeA`, `transposeB` and `accumulate`, and no kernel to write: the products a network's forward and backward passes need (#1148). Its speed is in the entries above ([gpu.md](gpu.md#matrix-products-gpumatmul)).
- **GPU kernels**: a function marked `@kernel` runs on the GPU, one thread per index, with `gpuLaunch(kernel, n, ...args)`, or by calling it when it is marked `@gpu`, on NVIDIA (CUDA), AMD (HIP) and Intel (Level Zero) GPUs, for executables and under the JIT. One program carries the code for every GPU and picks the driver when it runs (`TSLANG_GPU` chooses), and no GPU SDK is needed to compile or to run it (#1092, #1094, #1097). A kernel may take arrays of numbers, typed arrays, tuples, object types and class objects with overridden methods (#1103, #1108, #1111), make objects, call `instanceof`, `print`, the `Math` library and `Math.random` (#1113-#1115), use the program's variables, be an arrow (#1114), and call functions that call themselves (#1122). Grids of 2 and 3 dimensions, blocks with shared memory and barriers, warps and `Atomics` (#1096, #1097, #1100); `gpuReduce`, `gpuMin`, `gpuMax`, `gpuScan`, `gpuSort`, `gpuMap`, `gpuFilter` and `gpuFold`, with fused chains (#1096, #1113, #1116, #1122); `gpuBatch` and `GpuArray` keep arrays on the GPU between launches, which then do not wait (#1094, #1100, #1106, #1110, #1112, #1121). A read or write past an array's end stops the program with the kernel's name and the element (#1105, #1109). A ray tracer with a thread per pixel renders 512x512 in 1.4 ms on an RTX 5080 ([gpu.md](gpu.md)).
- `--emit=jit --dump-object-file` writes the JIT's object: it crashed before compiling anything (TSLANG 272)
- An element stored at a negative index (`a[-1] = v`, `a[k] += v` with `k < 0`) is a RangeError, under every memory model; with `--no-default-lib` it stops the program with "Invalid array index". It was stored below the array's elements: the heap block's count under rc and own, whatever came before the block under gc and none. JavaScript sets a property named "-1" there instead, which an array here has no place for (GitHub #1151)
- An element written into an array slot that holds null (`m.length = 2; m[1][0] = 5`, also with a call on the right side) is stored: the program crashed, or the write was lost (GitHub #1152)
- Large arrays start at places of their own in a memory page (Windows, rc, own and none): blocks of 64 KiB or more all started at the same offset, and a loop over several of them in step (the #1144 particle benchmark's `number[]` and `f32[]`) ran about 5 times slower than it does now, 205-235 ms instead of 35 (GitHub #1153)
- Stepping through a program built with `--di` stops once at each statement: the line table had a row for each expression and a column for each, and now has one row for a statement, so a debugger no longer goes back and forth over a statement written on several lines or back to a variable's declaration to release it at the end of its scope. A function is left at its closing brace (not at its first line), a constructor steps through its fields' initializers before its own statements, a callback written in a call keeps its own lines, and the compiler's own functions (a class's `.new` and `.instanceOf`, a cast's thunk, the reference counting routines) have no source line, so a debugger steps over them. Under CodeView the line table has no columns, as clang leaves them out: the Microsoft debuggers handle start columns without end columns badly. A default library built before this keeps its columns until it is rebuilt. The default library's generics made in the program (`Array.sort`, `join`) are shown in the library's file, not at lines of the program's past its end, and the code the compiler makes from TypeScript of its own (`Math.max`, printing an array, casting from `any`) is at no line of the program's; the functions a debugger steps over have no first line to stop at either
- A function of the program named as a function of the default library is the program's own: `function sleep(ms: number): string` beside the library's generic `sleep` compiles and is called (it took the library's type, "can't find return variable"), a program's `__is_any` or a generic function of that name is called instead of the library's, and one named as a function the library declares keeps the signature it is written with. The library's own code, its generics made in the program included (a `Map`'s hashing, `toSpliced`), still calls the library's
- **JSX** runs as it is: with no factory named, an element is a call of the default library's `h`, which makes a `JsxElement` (its tag, attributes and children) that prints and turns into a string as HTML (`print(<p class="x">a &lt; b</p>)` prints `<p class="x">a &lt; b</p>`). A tag that is a function is a component, called with the attributes and the children; `<>...</>` is a `Fragment`. tsc's default, `React.createElement`, is used only when named. When a statement fails with an error of its own, the "failed statement" error that followed it is no longer printed, and the error of a JSX factory that can't be found is shorter. Needs the default library of the same release
- A mixed array literal is typed as tsc types it: an array of the union of its elements' types, `[1, "a"]` a `(s32 | string)[]` and `[3, { a: 4 }]` a `(s32 | { a: s32 })[]` (they were tuples), so it can grow and takes either member. It stays a tuple where the context asks for one: destructured (`const [n, s] = [1, "a"]`, `[x, y] = [y, x]`), given to a tuple parameter or a generic one inferred as a tuple, or pushed into an array of tuples. Code that indexes such a literal as a tuple (`[1, [2, 2]][1][1]`, which tsc refuses too) needs a tuple type (`const t: [number, number[]] = ...`). A union of primitives and object shapes (`number | { a: number }`) can be cast and printed: each member is told apart by its tag, and `print([3, { a: 4 }])` prints `[ 3, { a: 4 } ]`
- An array literal of arrays with different element types is an array of their union: `[[...t], [3]]` is a `(number[] | s32[])[]` and `[[1, 2], ["x"]]` a `(s32[] | string[])[]` (they were tuples, `[number[], s32[]]`). An element read out of one (`a[0][1]`) is the element of the array the union holds, told apart by its element type
- -mm=own accepts three shapes it refused: the rest of a string array destructured (`const [w0, ...ws] = words`), a literal with a spread in it as an element of another (`[[...xs]]`), and a getter's string used after another getter or method is called (`this.name + " " + this.sides`, `` `${this.color} area=${this.area()}` ``: the string is copied, as a `let` holding it is). -mm=rc: a getter of a member some class declares `abstract` gives back the string it returns; the abstract member's empty getter made every override's result look borrowed
- -mm=own: a closure boxed into `any` and cast back to a function or null (`<F | null>box`, then `f ? f(n) : -1`) is given back with its box; it leaked both
- A union of literals of one type given to `any` (`const x: any = c ? 2 : 3`, `f(c ? 2 : 3)` of an `any` parameter) compiles: it failed with "'llvm.icmp' op requires all operands to have the same type"
- -mm=own leaks found by `--sanitize=address` are freed: a literal array of strings spread into a call (`ss.push(...["a" + i], "b")`, and the array the call is given), the rest array an array spread over a fixed parameter and a rest one fills (`withRest(...n)` of `withRest(a: any, ...args: any[])`), and a number given to a string field of a `const` (`const o: { name: string } = { name: i }`)
- -mm=own: an object literal boxed on the heap - one with a method (`{ x: 1, inc() { this.x++; } }`), or whose arrows capture locals - is given back when it ends; it was given back by nothing. Its interface view borrows it, and the box of what its arrows capture leaves what it borrows to its owners
- `let v: number[] | string;` declared without a value (a union that owns heap memory): with strict null checks a read before it is definitely assigned is an error on the read, "variable 'v' is used before being assigned" (TypeScript's TS2454); the declaration stays legal, and `let v!: T`, `v!` and reads in a nested function are not reported. The slot starts at its type's default - `""` for a string member, else `0`, else an empty array - which is what a read sees without strict null checks. -mm=own: the slot owns what it is given (`v = [4, 5, 6]` leaked the array), except one a `for (v of xs)` head assigns, which borrows each element as before. A union with none of those members (`A | B` of classes) keeps its slot as it was, and a branch that ends in a call of a `never` function is not seen as leaving
- More -mm=rc and -mm=own leaks and memory errors found by `--sanitize=address` are fixed: a constant array copied for a generic parameter (`first(["a"])`; under -mm=own `mk([1, 2, 3])` kept by the callee was freed twice), an array converted element by element for a call, the object a constructor that throws was making (`using r = new Boom(true)`), a class expression's object, a `using` block a `throw` leaves, an array spread into fixed parameters (under -mm=rc a box was freed before the call read it), a destructuring default's array, a view (`a.view(1, 2).length`), a rest of a constant array, a write through a key union, a `delete` in one branch, an array in a tuple given to a call, a rest array in a global's initializer, an indexer's `set` result, a number put into a string field (-mm=own freed it twice), a string-view `let` (-mm=own wrote past a one-byte copy), a cast back out of `any` (-mm=own), and a method bound to its own object (`this.fn = this.m` holds `this` weakly). -mm=own: `let s: string;` declared without a value starts as `""` and owns what it is given; an accessor implementing an `abstract` field says the field's `@lends("this")`/`@keeps("value")`; a global initialized from a value another owner keeps is an error, or counted with `--own-fallback=count`. Under `--sanitize=address` each heap block is one byte larger, so an empty array a global holds is not reported as leaked
- -mm=rc and -mm=own leaks found by `--sanitize=address` are freed: the string a bigint or an f32/f64 is made into (`print(5n)`, `"" + b`), the array an array method is called on when it is a literal (`[1, 2, 3].reduce(f, 0)`), a tag's strings array (-mm=own), and an array literal given to a union parameter (`f(u: number[] | string)`, -mm=own)
- `--sanitize=address` builds a Linux executable with AddressSanitizer: use after free, double free and out-of-bounds reads and writes of the heap, the stack and globals are reported where they happen (under -mm=rc and -mm=own also what leaks). The sanitizer's runtime comes from the clang resource directory of an LLVM with compiler-rt: `--clang-resource-dir`, `TSLANG_CLANG_RESOURCE_DIR`, or the LLVM tslang was built with. Under -mm=gc the collector's heap is its own, so only what the program allocates with malloc is watched there
- `Array.from(x, f)` maps as it copies (`Array.from([1, 2], (x, i) => x + i)`; an untyped arrow takes map's types, it was "can't find type by name"), and `Array.from({ length: n })` is n elements, each undefined, so `Array.from({ length: 3 }, (_, i) => i * 2)` is `[0, 2, 4]` (it gave `[ 3 ]`). An array-like object with elements of its own is refused. A `char` prints in quotes inside an array, as a string does (`[ 'a', 'b' ]`)
- An `Error` has JavaScript's `name` (each built-in error its own; a subclass may set it) and `toString()` ("RangeError: out"), so it prints and turns into a string (it was refused, and a caught one printed `[object Object]`), and a `stack`: toString()'s line, then `    at f (a.ts:7)` for each frame it was made from, at most 10, as V8 has it. Frames are named as the report of an uncaught exception names them: by the JIT, and in an executable with `--di` on Windows (else `program.exe+0x1a2b`); wasm has none. `stack` is made when read, and may be given another text. Needs the default library of the same release
- Values are made strings in the two forms Node has. `console.log` and `print` print the inspect form: `[ 1, 'a' ]` for a tuple, `[ 1, [ 2, 3 ] ]` for nested arrays, `[ 'x', 'y' ]` for a run-time `string[]`, `{ a: 1, f: [Function: f] }` for an object with a method, `-0`, and what an `any` holds (it threw "Can't cast from any type" for objects). `String(x)`, `"" + x` and templates give JavaScript's toString: `1,2` for an array or a tuple, `[object Object]` for an object without a `toString` (they gave the inspect form). `Number(s)` and `+s` read the whole string (`Number("abc")` is NaN, `Number("")` 0) and `parseFloat` the number at its start (NaN where there is none); `o + ""` asks `[Symbol.toPrimitive]` with the hint `"default"`. With the default library rebuilt: `console.log(null)` prints null (it crashed without strict null checks), `console.log` fills `%s %d %i %f %j %o %O %c` placeholders, and `Math.round(-2.5)` is -2 (C's round gave -3)
- **JSX** in `.tsx` files: an element is a call of a factory of your own (`h("div", { id: "a" }, "hi")`), as tsc emits it for `"jsx": "react"`, with tsc's rules for tags, attributes, text white space and entities. The factory is named by a `/** @jsx h */` comment, `--jsx-factory` or `"jsxFactory"` in tsconfig.json (default `React.createElement`), a fragment's tag likewise (`@jsxFrag`, `--jsx-fragment-factory`, `"jsxFragmentFactory"`). The automatic runtime (`"jsx": "react-jsx"`) is not supported. See [JSX](jsx.md)
- Migrated to **LLVM 23.1.6**
- A generic interface can name a deeper instantiation of itself (`interface I<T> { n?: I<T[]> }`, `interface Foo<T> { x?: Foo<Foo<T>> }`), as a generic class can: each level is made when it is used (it was TS2589)
- -mm=own: an ownership cycle is a compile error at the store or push that closes it, naming the objects: an object stored into itself (`a.self = a`), or into an object it already owns, kept by its constructor or moved into it, around a ring of any length (`const bb = new B(b); b.inner = bb` gives `ownership cycle: 'bb' is moved into 'b.inner', inside an object it already owns`; it crashed with "operand does not dominate this use"). Make a field in the cycle `@weak`, or use `--own-fallback=count`, which compiles it with a warning (the cycle is never freed)
- `-mm=own --own-fallback=count` is a general rule: what own refuses is left to `-mm=rc`'s counting, with a warning. A borrow that has no count of its own is now counted too: an object or array read out of a field or an element, or a call's result the callee only lends (`h.first()` returning `this.c`), used or kept after its owner may have been released or overwritten, also when the value may be missing (`Node | null`, an optional field). It is held until it is made again or the function returns; in a loop, only where no variable carries it into the next round (a list walked while its links are cut is still an error). A program plain own accepts builds the same with the flag. Some refusals are still errors with the flag; [own-memory-model.md](own-memory-model.md) lists them.
- A generic class can name a deeper instantiation of itself in a field or a method signature (`class Box<T> { inner?: Box<Box<T>>; same(o: Box<Box<T>>) { return o; } }`): the deeper one is made only when something uses it (it was TS2589). A method body that makes or reads the deeper one stays TS2589: every body of every instantiation is generated, so each level makes the next
- -mm=rc and -mm=own: `c.next = (c = c.next, null)` no longer writes into the node the right side freed (a list cut while walking it); a mapped type of more than 100,000 members, nested object types counted, is TS2589 as soon as it is built (it took seconds, and minutes in a debug compiler)
- `Map.entries()` gives `[key, value]` tuples and `Set.entries()` `[value, value]`, as in JavaScript (`JSON.stringify` writes them as arrays); under -mm=own a string put into one tuple twice is no longer freed twice; a debug compiler no longer stops on generators, a cast of an interface to `null`, or a closure given where a function of `any` is expected
- -mm=own: a local holding a global's value can be used after the global is given another one (`const n = G; G = mk(); print(n.x)`, or after a call that assigns `G`): it takes a reference of its own where own can't prove the borrow; the debug compiler no longer asserts on `<f32>"2.5"` or `<bigint>"7"`
- -mm=own: `c ? e : new B(1)` of a borrow `e` compiles (the merge takes a reference of its own to the borrow), and so does `let x: C;` declared without a value and given one later, a field's or a global's value too (it owns what it is given, counted where own can't prove the move)
- `{ ...src, k: 3 }` has the `k` written after the spread (it kept src's); under -mm=own a spread of a literal holding a new string no longer leaks it, and `<{ code: number }>a` of an `any` can be cast more than once, and of a box holding `{ code: 7 }`
- Recursive conditional types (`type Flat<T> = T extends (infer U)[] ? Flat<U> : T`); `{ x: string } & T` in a generic function (it was `never`); `s.toString()` and `s.description` of a symbol; `Object.assign` into a literal or into a value that has the fields, `Object.is`, `Object.create(null)`, `Object.defineProperty` of a value; `const t = { a: 1 }; t.a = 2` (a `const` literal's fields could not be written)
- Module syntax: `export { a, b as c }`, `export { a as default }`, `export ... from "./m"`, `export * from`, `export * as ns from`, `export = X` and `import x = require("./m")` work (they were errors); a `-mm=own` generator object's `next()` called by hand no longer leaks what it yielded; a module `const` beside top-level code can be read across a call of a function value another such const holds
- -mm=own: a generator can yield objects it got from another iterator (`yield*`, for-of, `next()` by hand)
- -mm=own: a generator's `next()` called by hand gives back what it yielded (a generator of strings leaked each value); a function read at run time can be given as another function type (an object literal's field for `(...args: A) => T`, a callback with fewer parameters), a closure or one that would escape its caller is refused
- `arguments.length` counts an `undefined` given in methods, constructors and generic functions too; under -mm=own a `yield*` of strings hands throw() to its delegate; `f!()` of an optional function that is missing throws a TypeError (it was skipped)
- `arguments.length` counts an `undefined` given (`h(1, undefined)` is 2) in a call by name; an optional value given to an `any` that holds nothing is `undefined`; a `yield*` hands throw() to a delegate typed with `throw` but no `return`, and under -mm=own to one a parameter holds
- -mm=own: a method whose override throws an object, called through the base class in a `try` whose `finally` yields, is a compile error at the call, not a stop at run time
- A function with parameters of different types can be given to `(...args: A) => T` (`A` is inferred as a tuple, `[number, string]`); under -mm=own, throw() of a generator paused in a `yield*` of numbers is handed to the delegate too
- `arguments.length` counts the arguments given, not the parameters declared; a generic arrow can be given to a generic parameter (`wrap(<T>(x: T) => x)`), and a function to `(...args: A) => T`; throw() of a generator paused in a `yield*` is handed to the delegate's throw(), which may catch it and go on yielding
- -mm=own: `for (const s of this.items) yield s` works in a generator method: the field is read again at each step (a field assigned during the loop is followed, unlike JavaScript's for-of)
- -mm=own: a field read through a union of object shapes can be returned as a borrow of the argument (`getBox(s: Sq | Ci) { return s.box; }`); a method that throws an object through a `finally` that yields is a compile error at the call
- -mm=own: a value moved in some branches of an `if ... else if` with no `else` is released on the others; `typeof a === "string"` narrows a `const` holding an `any`; a call that throws an object through a `finally` that yields is a compile error, not a stop at run time
- A closure in a closure of a parameter's default value works (`m(f = () => () => this)`), and under -mm=rc a closure made by a default value lives through the call; an exported arrow const and a const set from a later function's call work beside top-level code; a namespace declared in several blocks can have a non-exported class, function or variable of one name in each
- A destructuring `var` in a block is the function's (`{ var [a, b] = t; } a + b`); `Object.keys(o).push("z")` and other changes to an array a call made; a class method and a function of its namespace can share a name; a generator can be typed by a program's own iterator interface; a module arrow const can call a later one beside top-level code
- Names that start with `__` work as declared (`class A { __p = 7 }`, `o.__p`, `keyof A`); the compiler's own helpers are named with a `.`, so a program's `__unbox` is its own. The default library must be rebuilt with this compiler (its `__` symbols are no longer escaped)
- Each iteration of `for (let i ...)` keeps its own `i` for the closures made in it even when the body assigns `i` (0 1 2, not 3 3 3); a closure in a parameter's default value can read an earlier parameter
- An interface of one call signature takes a function (`interface Cb { (x: number): number }`); a getter can read itself; `for (var x in this)` walks a class's fields; an interface can extend a generic interface that a function shares its name with
- An object literal can be given a class whose constructor takes parameter properties (`const p: Point = { x: 0, y: 0 }`); a namespace `var` can be declared again; `fs.push(() => i)` into a `(() => number)[]`; closures may read `const`s declared after them in any order
- A typed `const` can hold a generic arrow (`const f: <p>(a: p) => p = <p>(a: p): p => a`); a namespace's functions see a `var` declared in a `for` or `if` of the namespace; a class can extend a module `const` set from a class (`const k = B; class D extends k {}`)
- A module `const` can name a class (`const k = B; new k()`); a `var` can be used before its declaration in a function (`x = 7; var x = one();`)
- A generic class can be given to a constructor type without type arguments (`make(Box, 4)`); `object` holds its value in a box under gc and none too, so `<C>a` of an `any` taken from an `object` works in every model but own
- Under -mm=rc an `object` holds its value in a box, as `any` does: a class object kept only as an `object` is freed with its fields; `let n: object | null = null; n === null` is true in every model
- Under -mm=rc and -mm=own an `unknown` variable owns the value it holds, as `any` does: a value assigned to one later is kept (rc read it freed, own leaked the old one)
- A class can be given to a generic constructor type (`make<T>(ctor: new (n: number) => T, n)` called as `make(Banana, 3)`); a typed local whose initializer has a method or arrow reading it (`const c: I = { m() { return c.v; } }`) compiles; under -mm=own a module `let u: unknown = 7.5` compiles
- Type guards can be passed as callbacks (`xs.filter(isDefined)`) or stored as functions returning boolean; a function taking a number can be given integers through a callback (`[1, -2, 3].filter(pos)`); narrowing `x?: number | string` with `typeof` no longer warns "casting from optional (undefined) value"; an object with accessors given to a type literal says to use an interface
- A module variable with a written type can be read by a method in its own initializer (`const a: { v: number; m(): number } = { v: 5, m() { return a.v + 1; } }`); `AsyncGenerator<number>` takes `yield 1`; a module `unknown` variable keeps its value under -mm=rc
- A subclass object can be given to a union of its base classes; `<Shape>a` reads a union of object shapes out of an `any`; `<object>{ ... }` is an object of its own (it pointed into the stack, and crashed under -mm=rc); private names written with escapes (`#\u{78}`) are found; a class field given a whole enum is a clear error
- A field of a union of object shapes or classes is read from the member the value holds: `s.kind` of `{ size: number; kind: "sq" } | { r: number; kind: "ci" }` read the first member's field whatever the value was. Shapes whose first field is a literal of their own (`{ kind: "sq"; ... } | { kind: "ci"; ... }`) and unions of classes (`A | B | null`) are stored without a type tag: the first field, or the object's class, says which member it is. Unions with such fields or classes change layout, so the default library has to be built again with this tslang
- `readonly` fields are enforced, as tsc enforces them: only the constructor of the class that declares one (its field initializers, and arrows it calls where they are written, `(() => { this.a = 1; })()`) writes it. `o.f = v`, `o.f += v`, `o.f++`, `[o.f] = ...`, `o[k] = v` with `k` naming it, and `delete o.f` elsewhere are compile errors in every memory model; until now they compiled. Under `-mm=own` a borrow of a `readonly` field then lasts as long as its object, across calls that may free other things. See [`-mm=own` guide](own-memory-model.md#reading-the-errors)
- `export default <expression>` (`export default 2 + 2`, `export default { ... }`, `export default helper`) and default imports: `import x from "./m"` names m's default export, whatever its name (`export default function f`, `export default class`, unnamed ones too). `import` also finds `<name>.d.ts`, a folder's `index` or `package.json` entry, and packages in `node_modules` / `node_modules/@types`
- A class can be read by a key known only at run time, as JavaScript reads it: `c[k]` with `k: string` gives `any` (`undefined` for a name the object does not have) and sees the object's **actual** class (a `D` held as a `C` has `D`'s fields, when `D`'s own module reads it by a run-time key or boxes it into `any`; a class of another module that is only exported is read by the keys of the class it is held as); `k in c` too. With `k: keyof C` (or a union of member names) the result is the union of those members' types, a method bound to its object, and `c[k] = v` writes when `v` fits every named field. `keyof C` now lists a class's methods and accessors as tsc does, and `keyof typeof C` its statics. Through `any`, a method now reads bound to its object instead of throwing. Each class carries a member table for this (the vtable's slot after `.instanceOf`, so the default library has to be built again with this tslang)
- A program checks the class layout of a shared library it imports as the library loads: built against one version of a library and run with another whose class fields moved, changed type or whose instance size changed, it stops before `main` with `library '<path>': <Class>.<field> moved from offset 8 to 16; rebuild this program against the new library` instead of reading the wrong fields
- `tsconfig.json` as the project file: `tslang -p .` (or `tslang` with no input file) reads the file to compile and the options from it, tslang's own in a `"tslang"` section (`"mm": "rc"`, `"emit": "exe"`), plus `strict`, `outFile` and `outDir` from `compilerOptions`, and `extends`. Options on the command line win. A `tslang --new` project gets the section, so `tslang` in its folder runs it. See [Project file](running.md#project-file-tsconfigjson)
- A shared library's declarations live in a file beside it, `<library stem>.d.ts` (`foo.dll` → `foo.d.ts`, `libfoo.so` → `libfoo.d.ts`), written by `--emit=dll` (and beside each object by `--emit=obj`). `import` reads them from there, so a library for any target can be imported on any host: an Android `.so` on Windows, say. They are no longer exported from the library itself (`__decls_*`), so a library built by an earlier tslang has to be built again before it can be imported
- New memory model **`-mm=own`**: single ownership inferred at compile time, like Rust's borrow checker. There is no collector and no reference counting, and a program whose ownership cannot be proven is a compile error. Shared ownership is opt-in with `Shared<T>`. See [Memory models](memory-models.md) and the [`-mm=own` guide](own-memory-model.md)
- **Android** targets (`arm64-v8a`, `armeabi-v7a`, `x86_64`, API 29+): executables and shared libraries linked through the Android NDK. The release zip carries the collector, async runtime and default library for all three ABIs. See [Compile for Android](android.md)
- Implemented `try/catch` exception handling in the **JIT** on Windows (x64 SEH unwinding via a custom LLJIT runtime)
- Migrared to **LLVM 22.1.8**
- Migrated to **Visual Studio 2026** (Windows build chain)
- JavaScript Built-in objects library [[Default Library repo](https://github.com/ASDAlexander77/TypeScriptCompilerDefaultLib/)]

- Visual Studio Code project

```bat
tslang --new Test1
```

- CMake project (mixed C++/TypeScript, `TSLANG` registered as a first-class CMake language)

```bat
tslang --cmake Test1
```

Generates a ready-to-build project (`CMakeLists.txt`, `CMakePresets.json`, `main.cpp`, sample `.ts` sources and the `cmake/` TSLANG language modules). Build it with:

```bat
cd Test1
cmake --preset default && cmake --build --preset default
```

- Strict null checks

```typescript
let sn: string | null = null; // Ok
let s: string = null; // error
```

- Improved `Template Literal Types`

```typescript
type Color = "red" | "green" | "blue";
type HexColor<T extends Color> = `#${string}`;
```

- Public, private, and protected modifiers

```typescript
class Point {
    private x: number;
    #y: number;
}

const p = new Point();
p.x // access error
p.#y // error
```

- Class from Tuple

```typescript
class Point {
    x: number;
    y: number;
}

class Line {
    constructor(public start: Point, public end: Point) { }
}

const l = new Line({ x: 0, y: 1 }, { x: 1.0, y: 2.0 });
```

- Compile-time `if`s

```typescript
function isArray<T extends unknown[]>(value: T): value is T {
    return true;
}

function gen<T>(t: T)
{
    if (isArray(t))
    {
        return t.length.toString();
    }

    return "int";
}

const v1 = gen<i32>(23); // result: int
const v2 = gen<string[]>([]); // result: 0
```

- Migrated to LLVM 19.1.3

- Improved `generating debug information` — more info here: [Wiki:How-To](https://github.com/ASDAlexander77/TypeScriptCompiler/wiki/How-To#compile-and-debug-with-visual-studio-code)

```bat
tslang --di --opt_level=0 --emit=exe example.ts
```

- [More What's New entries on the wiki](https://github.com/ASDAlexander77/TypeScriptCompiler/wiki/What's-new)

## Roadmap

- [x] Migrating to LLVM 22.1.8
- [x] Shared libraries
- [x] JavaScript Built-in classes library
