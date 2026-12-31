# Performance

Benchmarks of tslang under each memory model against Rust and C++ ports of the same code.
See [memory-models.md](memory-models.md) for what the models are. How long the compiler itself
takes is under [Compile time](#compile-time) at the end.

**Compared with Rust:** under `-mm=own`, tslang matches Rust on numeric array loops and runs
within about 1.35x of idiomatic Rust on an object-heavy ray tracer, about 6.6x faster than the
same program written with Rust's `Rc` for every object. Written without interfaces and closures,
as Rust code with enums is, the ray tracer takes the same time as that Rust code under every
memory model (measured on Linux x64). Put shortly: within 1.1-1.4x of idiomatic
Rust, and on par for tight array loops. These are two benchmarks of our own, measured on Windows
x64; on the ray tracer the remaining gap is in code generation (calls through interfaces, structs
returned through memory), not in memory management, since `-mm=own` runs within a few percent of
`-mm=none`, which frees nothing.

The ray tracer benchmark in [tslang/benchmarks/raytrace](../tslang/benchmarks/raytrace/README.md)
(`raytrace.ts` at 512x512; release build, Windows 11 x64, median of 9 runs, measured 2026-11-10)
against Rust and C++ ports of the same code. The benchmark's copy marks `Vector` and `Color` as
`@value` classes and `Ray` and `Intersection` as `@value` interfaces, so they are structs passed by
value rather than heap objects; `-mm=own` builds `rtbench_own.ts`, the same program with the
shared surfaces as `Shared<T>` handles.

| build | time | vs Rust (values) |
| --- | --- | --- |
| `-mm=gc` | 73 ms | 1.3x slower |
| `-mm=none` | 73 ms | 1.3x slower |
| `-mm=own` | 76 ms | 1.35x slower |
| `-mm=rc` | 96 ms | 1.7x slower |
| Rust, values (`Copy` vectors and colors) | 56 ms | |
| C++, values (clang -O3 / MSVC /O2) | 52 / 70 ms | |
| Rust, every object in an `Rc` | 500 ms | 8.9x slower |
| C++, every object in a `shared_ptr` (clang / MSVC) | 834 / 908 ms | 15x slower |

On 2026-10-21, before `@value`, every vector and color the program computed was a heap object and
the same benchmark took 1298 ms under `-mm=gc` and 599 ms under `-mm=rc`; `@value` took it to 255
and 172 ms. The rest of the gain came from capturing parameters by copy instead of in heap cells,
calling methods nothing overrides directly, and testing a union for null without a tag. `-mm=rc`
still pays for retains and releases in the inner loops. The benchmark's README has every step and
the earlier results. `-mm=rc` went from 110 to 96 ms when retains and releases through an
interface began changing the count inline; what it still pays over the other models is counting
itself, not thread safety (atomics are only used for blocks shared between threads).

The same ray tracer written without interfaces and closures, the way a Rust program with enums
and `match` is (`rtbench_static.ts`: a thing is one `@final` class with a shape tag and a
`switch`, the rest `@value` classes and free functions), against that Rust program
(`rust/src/bin/static_dispatch.rs`). Ubuntu 24.04 x64, a 4-core cloud VM, release build, median of
21 runs, measured 2026-11-11:

| build | time | vs Rust (enums) |
| --- | --- | --- |
| `-mm=gc` | 50 ms | the same |
| `-mm=none` | 50 ms | the same |
| `-mm=own` | 50 ms | the same |
| `-mm=rc` | 51 ms | the same |
| Rust, enums and `match` | 50 ms | |
| Rust, `dyn Thing` (the port above) | 113 ms | |

On the same machine the version with interfaces above (`rtbench.ts`) takes 77 ms under `-mm=gc`,
78 under `-mm=none`, 82 under `-mm=own` and 111 under `-mm=rc`, against 116 ms for the Rust port
with `dyn Thing` and 70 ms for the C++ port: a call through an interface or a callback now first
tries, as direct calls, the few functions of the module it can be. With `@final interface Thing`
(only classes of this module implement it) no call through a pointer is left, and it takes 71 ms
under `-mm=gc` and `-mm=none`, the C++ port's time, and 106 ms under `-mm=rc`.

With nothing called through a vtable or a function value the four memory models run alike, and
tslang takes the time of the Rust program (under `-mm=none` it executes 606 million instructions
against Rust's 604 million). It was 1.2x (60 ms) before seven changes to the optimizer made for
this benchmark: an array's length and data are read without a branch on null, a C math function
is the LLVM intrinsic (TypeScript has no `errno`), `--emit=exe` makes functions that are not
exported internal, the inliner's threshold at `--opt_level=3` is 325, jump threading runs before
the first SimplifyCFG, a select over a phi with a constant is made a branch again once its
function's callees are inlined, and under `-mm=rc` a local alias is not counted where nothing can
release what it names. The steps, their open questions and what is left are in
[docs/raytrace-rust-parity.md](raytrace-rust-parity.md).

Loops over arrays are measured by [tslang/benchmarks/numeric](../tslang/benchmarks/numeric/README.md):
six kernels over flat arrays of 4096 elements, with Rust and C++ ports. On Windows 11 x64 (release
build, median of 15 runs, ms, measured 2026-11-10):

| build | saxpy | triad | stencil | dot | matmul | hash |
| --- | --- | --- | --- | --- | --- | --- |
| `-mm=gc` | 87.8 | 107.9 | 92.5 | 91.6 | 53.8 | 64.6 |
| `-mm=rc` | 86.2 | 114.4 | 93.9 | 94.8 | 56.7 | 65.5 |
| `-mm=none` | 88.1 | 112.6 | 95.1 | 92.6 | 53.4 | 62.7 |
| `-mm=own` | 85.6 | 111.8 | 94.1 | 91.2 | 53.8 | 62.3 |
| Rust (`Vec<f64>`, iterators) | 77.0 | 93.5 | 94.7 | 93.5 | 52.0 | 65.4 |

On Ubuntu 24.04 x64 (a 4-core cloud VM, median of 9 runs, ms, measured 2026-11-10):

| build | saxpy | triad | stencil | dot | matmul | hash |
| --- | --- | --- | --- | --- | --- | --- |
| `-mm=gc` | 85.5 | 93.3 | 97.5 | 93.2 | 23.2 | 44.6 |
| `-mm=rc` | 97.9 | 95.0 | 98.8 | 98.1 | 28.7 | 44.7 |
| `-mm=none` | 88.7 | 93.8 | 97.3 | 93.6 | 23.2 | 43.8 |
| `-mm=own` | 87.1 | 94.7 | 97.3 | 96.5 | 26.7 | 48.0 |
| Rust (`Vec<f64>`, iterators) | 68.2 | 76.0 | 103.4 | 94.9 | 20.6 | 44.4 |
| C++ (`std::vector`, clang -O3) | 69.0 | 75.2 | 107.4 | 93.5 | 30.1 | 42.8 |

Here the memory model does not matter: the loops allocate nothing, and all four models vectorize
them. tslang is level with Rust and C++ on four of the kernels and takes about 1.25x as long on
saxpy and triad. Under `--emit=jit` the loops are vectorized for the host's CPU (AVX2 on that
machine) rather than the baseline x86-64 an executable targets, which made saxpy, triad, matmul
and hash 15-25% faster than the JIT of the release before it. The same ray tracer on that Linux
machine takes 128 ms under `-mm=gc`, 123 under `-mm=none`, 130 under `-mm=own` and 238 under
`-mm=rc`, against 103 ms for the C++ port; the benchmarks' READMEs have the full tables.

A floating-point sum or product in a loop (dot's `s += x[i] * y[i]`) is added in the order the
program wrote it, as JavaScript adds it, so it runs one addition at a time. `--fast-reductions`
(off by default) lets such a sum be added in another order: the loop is vectorized into several
partial sums added at the end, and dot takes about 0.75x as long. The result may then differ in
its last bits from the program's order, from one CPU to another, and between `--emit=jit` and an
executable. Only those sums change: a product summed keeps its order, and nothing else gets
`--fast-math`'s freedoms (contraction into FMA, reciprocals, approximate math functions).

## Checked array reads (`--check-reads`)

An array element is read without a check by default. `--check-reads` ([running.md](running.md)) throws a `RangeError` for one
outside the array. Measured on Windows with `-mm=gc --opt --opt_level=3`: half of 39 small everyday programs (sorting,
grouping, parsing, maps) took under 1% longer; all of them together 4%, the slowest, a grouping, 1.6x. A loop that only does
arithmetic over a `number[]` may no longer be vectorized, and took up to 6 times as long. Typed arrays do not change.
`// @check-reads false` at the top of a file leaves that file's reads unchecked in a program compiled with the option.

## The CPU a program is compiled for

A compiled program (`--emit=exe`, `obj`, `dll`) runs on any 64-bit x86 CPU: it uses SSE2 and nothing later.
`--mcpu` names a newer one, and the loops then use what it has - vectors of four doubles, `popcnt`, `roundpd`,
fused multiply-add:

```
tslang --emit=exe --opt --opt_level=3 --mcpu=x86-64-v3 app.ts -o app.exe
```

| `--mcpu` | runs on |
|---|---|
| `x86-64` (the default) | every 64-bit x86 CPU |
| `x86-64-v2` | SSE4.2 and `popcnt`: 2009 and later |
| `x86-64-v3` | AVX2, BMI2, FMA: Intel from 2013 (Haswell), AMD from 2015 |
| `x86-64-v4` | AVX-512 |
| `native` | the machine that compiles |

A program built for a newer CPU stops with an illegal instruction on an older one. `--mattr=+avx2,+popcnt` adds
single features; `--mcpu=help` lists the names. `--emit=jit` compiles for the machine it runs on, with no option.

What it is worth, 4096 elements, ms (Node 26 beside it):

| loop | default | `x86-64-v3` | Node |
|---|---|---|---|
| bits counted, `while (x != 0) { x &= x - 1; t++; }` | 158.8 | 1.0 | 100.4 |
| `o[i] = Math.trunc(a[i] * 3)` | 26.5 | 14.0 | 32.9 |
| `o[i] = Math.round(a[i] * 3)` | 65.4 | 23.3 | 71.6 |

## Float32Array: numbers when read, floats when stored

An element read from a `Float32Array` is a number, as in JavaScript: `f[i] * 3` is worked out in double precision
and gives what Node gives, and only a store into the array rounds to a float. The same for the variable of
`for (const v of floats)` and for a variable given no type (`const x = f[i]`).

One operation stored straight back - `o[i] = a[i] * b[i]` - rounds to the same float either way, and the loop stays
one over vectors of floats. Two or more - `o[i] = a[i] * b[i] + c[i]` - are worked out in doubles, vectors half as
wide. Where the speed matters more than the last digits, say that the values are floats:

```ts
for (let i = 0; i < o.length; i++) {
    const x: f32 = a[i], y: f32 = b[i], z: f32 = c[i];
    o[i] = x * y + z;       // single precision, vectors of floats
}
```

An array declared `f32[]` holds floats and its elements are read as floats: nothing changes there.

## filter, map, reduce in one line

```ts
const total = items.filter(i => i.active).map(i => i.price * i.count).reduce((s, v) => s + v, 0);
```

is compiled as one loop over `items`: no array is made for what the filter keeps or for what the map gives. That
holds when the functions are written in place as arrows of one expression that only read (no assignment, no call
but of `Math`), the line ends in a `reduce` with a first value, and the result is a number or a boolean. Over
4096 numbers the line takes a fifth of the time of the three library calls (and of Node's), in every memory model.

A function that does something (a call, an assignment, a block body), an index parameter, or a typed array keeps
the three calls, in their order.

## Building a string

A string's length is in front of its text, so `s.length` is a read (#2424). It shares the 8 bytes every heap
block has in front of it with the reference count, 32 bits each, so a string takes no more memory for it. An append still can't write into a
string something else may hold, so `s += x` used to allocate the whole result, copy both parts and let the
old string go: a string built a piece at a time took time quadratic in its length (a million one-character
appends: 20 s under `-mm=rc`, 128 s under `-mm=none`).
Now an append to a local `string` variable goes in place: the compiler keeps the text's length and its
buffer's size beside the variable, and `s += x`, `s = s + a + b` and `` s = `${s}...` `` copy only the
new parts, the buffer growing by doubling. The same million appends take under 0.2 s in every model, and
the default library's JSON test on wasm64 went from 1.3 s to 0.11 s.

What it does not cover: a field (`this.s += x`), a variable a closure captures, a generator's variables
(they live in its state object), a concatenation where the variable is not first (`s = x + s`), and in an
async function a variable an `await` reads (`await g(s)`) or `s += await h()` - these copy as before. A value read from the variable and kept (copied to another variable, pushed, passed,
returned) is never written again: the next append copies into a new buffer, and a buffer with more than
4096 bytes and more than a quarter of its text's length spare is first shrunk to its text. A read that keeps nothing
(`s.length`, a comparison, `print`) leaves the buffer the builder's. `--no-string-append-builder` turns it
off. The design is in [superpowers/specs/2026-12-10-string-append-builder-design.md](superpowers/specs/2026-12-10-string-append-builder-design.md).

## Compile time

`--mlir-timing` prints where a compilation spent its time when the compiler exits: MLIR
generation, each MLIR pass, the translation to LLVM IR, LLVM's optimizations and code emission.
It works with every `--emit`; under `--emit=jit` the report is printed before the program runs
and does not include the machine code the JIT emits as the program first calls it.

```
tslang --emit=obj --mlir-timing program.ts -o program.obj
```

Measured on Windows 11 x64 with the release compiler, `--no-default-lib`, on 2026-11-15:

| input | build | time |
| --- | --- | --- |
| hello world | object | 23 ms |
| hello world | executable | 92 ms |
| the ray tracer benchmark (328 lines) | executable, `--opt_level=3` | 244 ms |
| 2,000 functions of 5 lines | object | 1.7 s |
| 2,000 classes of 5 lines | object | 2.6 s |
| 2,000 classes of 5 lines | object, `--opt_level=3` | 1.7 s |

Functions compile at about 5,500 lines a second, and twice the source takes twice the time.
So do classes, within a tenth: from 4,000 to 8,000 classes every stage takes 2.0 to 2.5 times as
long, and the whole compilation 2.2 times (5.5 s and 11.9 s).
