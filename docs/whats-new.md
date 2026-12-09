# What's new

- A VS Code extension, [`editors/vscode`](../editors/vscode/README.md), shows tslang's errors and warnings while you type (s32 literals, strict nullability, `-mm=own`'s ownership errors): it runs `tslang --emit=check -` on the open file's unsaved text, with the options of the nearest `tsconfig.json` and its own `tslang.args`, and a note under an error shows as its related information. It has no dependencies and no build step: copy the folder to VS Code's extensions, or package it with `vsce`
- `--emit=check` reports the errors and warnings a build would and writes nothing, for an editor to run on save ([running](running.md#checking-a-file-without-building-it)). `--emit=mlir` stops before `-mm=own`'s ownership passes and missed their errors. The build tasks of a project `tslang --new` writes put tslang's errors in VS Code's Problems panel: their problem matcher was the Microsoft compiler's, `file(line,col)`, which none matched
- An error is shown once, at its cause. A variable whose initializer has an error of its own (`let a: string = 5`, an unknown name, a call with the wrong arguments) no longer adds "Can't resolve variable 'a' type", and a class's member that is not there (`c.nope`) is one error, "can't resolve property/field/base 'nope' of class 'C'": "Class member 'nope' can't be found" and "Can't resolve property 'nope' of type C" followed it
- A string returned from a function that returns a number (`function g(): number { return "s"; }`), or a number or boolean where it returns a string, is an error, as the assignment of one to the other has been since #798 (TS2322). It compiled, converting the value: `"s"` became NaN. Methods and an arrow's body (`(): number => "s"`) too
- `gpuMatMul` of floats is faster on AMD GPUs. On the RX 7900 XTX at 4096³, a·b went from 11-14 to 18-20 TFLOPS, aᵀ·b from 17 to 19-20 and a·bᵀ from 7.5 to 9. That makes up for the 10-20% that a·b and aᵀ·b had lost in the change below. The kernels now ask for at most 4 waves per SIMD (a·b) or 6 (the others). LLVM had kept their registers few enough for 7 waves, and with fewer registers to choose from it pairs fewer multiply-adds into RDNA's two-at-once `v_dual_fmac`.
- `gpuMatMul` is faster. On the RTX 5080, `float` a·b at 4096³ went from 12.6 to 18.7 TFLOPS, aᵀ·b from 16.9 to 26.9 and a·bᵀ from 8.9 to 13.4. Sizes that don't fill the 64 x 64 tiles gained most: 1000³ went from 1.3 to 8.5 TFLOPS, and a 1 x 4096 x 4096 product from 2.6 to 0.7 ms. On the RX 7900 XTX, a·bᵀ about doubled and small batches run 4 to 6 times faster, but a·b and aᵀ·b of full tiles are 10 to 20% slower. Three changes:
  - The steps of `k` past the last 16 no longer spill registers.
  - Rows that start 16-byte aligned are read in 16-byte loads.
  - A tile at the matrix's edge is a loop of its own, with its loads clamped to the matrix.

  Intel GPUs' arrays are now 64-byte aligned, as CUDA's and HIP's already were.
- An exception out of an awaited expression is caught by a `try` around the `await` (`try { await f(); } catch (e) { ... }`), on every target and in every memory model. The expression runs as a task of the async runtime, outlined into a function of its own, and what it threw ended that task, not the awaiting function: the program stopped (std::terminate, or "Awaited async operand is in error state"), or with `--opt` the throw was lost and the code after the `await` ran. The task now catches it and throws it again after the `await`, so a `finally` runs and an outer `catch` gets it as for any throw. An await inside another's awaited expression (`await f(await g())`) runs in that one's task. Under `-mm=own` a caught object thrown again moves out of the catch variable, through an `await` and in `catch (x) { throw x; }` written out: it stopped the program ("-mm=own cannot copy an 'any' that holds an object"), the throw copying the variable it was emptying. So does a caught object kept in a variable and thrown later (`try { try { f(); } catch (x) { e = x; } if (failed) throw e; } catch (e2) { ... }`), which stopped the same way: a `catch` around the throw went on to the variable's release, so the throw moved its value on some paths only; the throw now empties the variable. An object thrown through a `finally` that yields or awaits, or out of a call in such a `try`, runs too (it was a compile error, "thrown through a finally block that yields is not supported"): the finally keeps it in such a variable. And `[t, this.e] = [this.e, t]` of an `any` field holding an object hands the value over, as for any other type, where it stopped the program. The same shapes written out in a generator run as well (`let e: any; try { f(); } catch (x) { e = x; } yield 1; throw e;`, and `throw f` of a generator's own `any` variable): a generator's catch variable is a local of its `next()` now, not a field of the generator, so `e = x` moves it, and the throw takes what the variable holds where nothing reads it afterwards. A catch variable read by a closure of its clause (`catch (x) { const read = () => x.code; read(); }`) reads what was caught in the default memory model too (it read something else: "Can't cast from any type"), and under `-mm=rc` and `-mm=own` it is released once where a `try` is around the clause's (it was released twice, a crash on wasm). Under `-mm=rc` a closure that reads or writes a generator's variable (`function* g() { let text = ...; const read = () => text.length; ... }`) borrows it: the variable is a field of the generator, and the closure released it as a cell of the heap when it went (a bad free on wasm32, unnoticed natively). Such a closure must not be called after its generator is gone. And under `-mm=rc` a `var` of a string, an array or an object declared in a block of a generator (a catch clause, a `try`, a loop's body) keeps its value over a `yield`: it read null after one. Also fixed on the way: an async generator's `yield await f()` (or `const v = await f()` between its yields) of a value that owns heap memory compiles under `-mm=rc` and `-mm=own` ("operand #0 does not dominate this use")
- **Emscripten** (`wasm32-pc-emscripten`) has a default library of its own, the whole library as on Linux: the C++ wrappers (strings, `RegExp` on `std::regex`, dates, `process`) built with `em++`, and a single-thread async runtime. A program linked with `em++` (`-fwasm-exceptions`) or by tslang itself (`--emit=exe`) needs no JavaScript host and no C stand-ins for `stdio_write`, `boundedCopy`, `tslang_os_result_copy_to`, `regexp_*` or `mlirAsyncRuntime*`. tslang's own link takes Emscripten's libc++ and the standalone C library with memory growth, ahead of libc, so the time functions work and the heap grows (a standalone program had 128 KB). The default library's Linux OS layer declares `snprintf` and `setlocale` with C's results and `convertInteger` as its declaration has it, which wasm-ld made traps. A `main(argc, argv)` is named `__main_argc_argv`, the name Emscripten's C runtime calls, and a `printf` declared without a result gets C's `int`, as `puts` and `time` do. Built by the default library's `scripts/build_emscripten.*`; `node tslang/test/wasm/run_tests.mjs --triple=emscripten` runs the test corpus under Node's WASI (GitHub #1144 item 3c)
- Large arrays start at places of their own in a memory page on Linux too (rc, own and none, an executable and the JIT): mimalloc, which is a Linux program's `malloc`, gave every block of 64 KiB or more the same offset in a page, so a loop over several such arrays in step could run about 3 times slower, depending on where they landed (the #1144 particle benchmark's `f32[]` under `-mm=none`: 106-117 ms, now 32) (GitHub #1153)
- Under `-mm=own` a module that exports a function taking a typed array (`export function scale(a: Float32Array, n: int)`) compiles with `--emit=obj` and `--emit=llvm`: the default library's `copyWithin`, `fill`, `reverse` and `sort`, which return `this`, did not say so in their signatures, which a caller in another module goes by (TSLANG 267)
- A `Float16Array` runs under the JIT in every memory model: the conversions to and from half precision were found under `-mm=gc` alone ("Symbols not found: [ __truncdfhf2 ]")
- `--fast-reductions` (off by default) lets a floating-point sum or product in a loop (`s += x[i] * y[i]`, `p *= a[i]`, `s -= a[i]`) be added in another order, so the loop is vectorized: the numeric benchmark's dot takes about 0.75x as long, as with `--fast-math`. Its result may differ in the last bits from the order the program wrote, between CPUs, and between `--emit=jit` and an executable. Nothing else changes: a product summed keeps its order, and no other floating-point code gets `--fast-math`'s contraction, reciprocals or approximate functions. Without it a sum keeps JavaScript's left-to-right order and stays scalar (GitHub #1144)
- An object literal pushed into an array of its shape (`ps.push({ x: i, bump() { this.x += 10; } })` of a `{ x: number, bump(): void }[]`, `unshift` too) is made as that shape, as one assigned to an element is: made on its own, its `x` was the s32 of `i`, and its method read and wrote an s32 in the element's `number` (`bump()` made `1` into `1.0000000000000022`) (TSLANG 268)
- A GPU program builds with `--emit=exe` and `--emit=obj` again (Windows, a tslang with the AMD backend): the Windows linker options of a program's entry were copied into the AMD kernels' object, whose writer stopped the compiler with "invalid llvm.linker.options" (TSLANG 271)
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
