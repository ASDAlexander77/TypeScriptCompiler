# Numeric loops over arrays: memory models vs Rust and C++

`nbench.ts` is six tight loops over flat arrays, the code a vectorizer is for. The ray tracer in
`../raytrace` is scalar code with calls through interfaces, so it cannot show whether loops are
vectorized; this one can. `rust/` and `cpp/` hold ports of the same kernels, written the way each
language's programmer would (`Vec<f64>` with slices and iterators, `std::vector<double>`).

| Kernel | Loop | Notes |
|---|---|---|
| saxpy | `y[i] += a * x[i]` | element-wise, two arrays |
| triad | `z[i] = x[i] * y[i] + c` | element-wise, three arrays |
| stencil | `dst[i] = (src[i-1] + 2 src[i] + src[i+1]) / 4` | neighbours of one array |
| dot | `s += x[i] * y[i]` | a floating-point reduction: strict IEEE order keeps it scalar in every language without fast-math (tslang: `--fast-reductions`) |
| matmul | `c[i][j] += a[i][k] * b[k][j]` | 64x64, flat arrays, i-k-j order |
| hash | `h[i] = (h[i] * 31 + g[i]) & 0xffff`, summed | `int[]`, with an integer reduction |

Arrays hold 4096 elements (32 KB of doubles), so the loops measure the generated code and not the
memory bus. Every kernel ends in a check value, and every build prints the same six. No kernel needs
floating-point operations reordered; the C++ port is built with `-ffp-contract=off` so that clang
does not fuse `a * b + c`, which changes the low digits.

Run (needs a Release tslang, and cargo and clang++ for the ports):

```
TSLANG=<path to tslang> bash tslang/benchmarks/numeric/bench.sh
```

- tslang: `--emit=exe --opt --opt_level=3 --no-default-lib --mm=<model>` (`--no-default-lib`
  because the file declares its own `floor`/`fmod`)
- `JIT_LIB=<libTypeScriptRuntime.so>` adds a row per model under `--emit=jit`, the JIT cache warm
- Rust: `opt-level=3`, `lto="fat"`, `codegen-units=1`, `panic="abort"`
- C++: `clang++ -std=c++20 -O3 -ffp-contract=off`

With a kernel's name as its argument a program runs only that kernel, which is how `bench.sh` times
them one by one. A JIT figure includes the compiler's start-up, about 13 ms here.

## Results 2026-12-08: alias tags and loop splitting, Windows

Release, Windows 11 x64, `bench.sh` under Git Bash, median of 9 runs after a warm-up, ms; every build prints the
same check values. "base" is main after #1154 (part a of GitHub #1144); "tags" is the branch that adds alias tags,
IRCE, grow-check splitting and integer bounds for `number`-bounded loops (part b); "no tags" is that branch with
`--no-alias-tags`.

| Build | saxpy | triad | stencil | dot | matmul | hash |
|---|---|---|---|---|---|---|
| tslang gc, base | 153.2 | 161.8 | 166.4 | 106.2 | 97.8 | 205.8 |
| tslang rc, base | 150.0 | 162.7 | 159.8 | 96.6 | 97.0 | 209.8 |
| tslang none, base | 154.1 | 161.8 | 163.4 | 101.2 | 93.8 | 208.8 |
| tslang own, base | 152.6 | 158.6 | 168.0 | 98.0 | 104.9 | 210.2 |
| tslang gc, no tags | 153.4 | 161.7 | 163.7 | 99.7 | 94.5 | 210.3 |
| tslang own, no tags | 152.4 | 163.7 | 169.7 | 98.8 | 103.0 | 213.3 |
| tslang gc, tags | 92.1 | 114.4 | 122.1 | 97.4 | 63.0 | 67.7 |
| tslang rc, tags | 90.9 | 115.7 | 123.1 | 99.2 | 62.9 | 68.1 |
| tslang none, tags | 91.1 | 117.6 | 128.2 | 99.5 | 63.6 | 67.7 |
| tslang own, tags | 92.0 | 113.8 | 128.4 | 97.6 | 60.8 | 71.6 |
| Rust | 82.7 | 99.5 | 102.0 | 97.7 | 58.5 | 69.3 |

- Main had stopped vectorizing these loops since the 2026-11-10 tables below: the base's optimized
  IR of `nbench.ts` (`-mm=none`) has no vector instruction, and saxpy's loop calls `.array_grow`,
  because an element write past the end grows the array. With the tags a store to an element is
  known not to write a header, the length check is split out of the loop when the array is long
  enough on entry, and the same IR has 119 vector instructions. The kernels are level with Rust
  again, except stencil (1.2x) and triad (1.15x).
- `--no-alias-tags` gives the base's figures: the splitting passes find nothing to do without the
  tags. `--no-loop-splitting` turns the splitting passes off and keeps the tags.
- Merged with main's negative-index RangeError (#1155), the branch's figures are the same within
  noise (gc 92.3 / 115.8 / 132.1 / 98.3 / 63.6 / 69.5; Rust 81.7 / 97.9 / 97.3 / 97.5 / 56.9 / 69.4),
  except own's stencil, 144.5 (still vectorized).
- dot stays scalar in every build: a floating-point sum keeps JavaScript's left-to-right order.
  `--fast-reductions` (off by default) lets it be reordered: dot is vectorized into two partial sums
  of two, with the same check value, and took 66-70 ms against 92-93 strict under `-mm=rc` (median of
  15, a busier machine than the table's), as `--fast-math` does (67-72).
- The C++ port did not build on this machine (the installed clang 21 is older than the MSVC
  standard library wants), so it has no row.

## Results 2026-11-10: Windows

Release, Windows 11 x64; main d64978ed, and the same tree with the heap's release and resize
declared not to capture their block (below). `bench.sh` runs under Git Bash; the lib paths
(`TSLANG_LIB_PATH`, `GC_LIB_PATH`, `LLVM_LIB_PATH`) point at the build tree. Median of 15 runs
after a warm-up, ms; every build prints the same check values. The "after" rows are one run, in
which Rust too was about 10% slower than in the "before" run: compare a row with the Rust row of
its own run.

| Build | saxpy | triad | stencil | dot | matmul | hash |
|---|---|---|---|---|---|---|
| tslang gc | 87.3 | 112.3 | 97.3 | 96.7 | 57.3 | 66.8 |
| tslang rc | 130.9 | 150.4 | 146.7 | 94.5 | 84.9 | 157.7 |
| tslang none | 88.1 | 112.7 | 92.2 | 94.2 | 60.9 | 67.0 |
| tslang own | 88.7 | 114.2 | 93.3 | 94.7 | 59.4 | 160.0 |
| Rust | 85.9 | 98.4 | 97.1 | 95.0 | 55.5 | 66.8 |
| C++ (clang) | 133.4 | 145.9 | 143.5 | 93.3 | 75.2 | 157.8 |
| tslang rc, release does not capture | 92.3 | 117.8 | 102.2 | 103.6 | 68.5 | 75.1 |
| tslang own, release does not capture | 99.9 | 121.4 | 108.2 | 103.2 | 68.7 | 75.0 |
| Rust, the same run | 93.8 | 106.6 | 107.1 | 109.4 | 64.0 | 76.1 |

- On Windows, under every memory model but gc, `malloc`, `realloc` and `free` become the process
  heap's `__tslang_heap_*` helpers (ProcessHeapPass). LLVM declares the C `free` and `realloc` not
  to capture the block they are given; the helpers did not say so. A header that a function may
  release on any path then counted as escaped, so a store to the elements might have written it,
  and the loop loaded the elements' pointer again on every iteration. The rc executable had 8
  packed floating-point and integer instructions, against 234-282 for gc, none, own and Rust, and
  own's `hash` loop was not vectorized either. Linux does not run the pass. Declared `captures(none)`, rc and
  own are level with Rust on every kernel.
- The resize's result is `noalias` too, as LLVM says of `realloc`. That first broke five array
  tests: the resize was declared `allockind("realloc,uninitialized")`, and with the result fresh
  LLVM read the grown block's old elements as undefined (`b[0]` after a splice). LLVM declares
  `realloc` `allockind("realloc")` alone, and so does the helper now. A later, quieter run with
  both changes, ms:

| Build | saxpy | triad | stencil | dot | matmul | hash |
|---|---|---|---|---|---|---|
| tslang gc | 87.8 | 107.9 | 92.5 | 91.6 | 53.8 | 64.6 |
| tslang rc | 86.2 | 114.4 | 93.9 | 94.8 | 56.7 | 65.5 |
| tslang none | 88.1 | 112.6 | 95.1 | 92.6 | 53.4 | 62.7 |
| tslang own | 85.6 | 111.8 | 94.1 | 91.2 | 53.8 | 62.3 |
| Rust | 77.0 | 93.5 | 94.7 | 93.5 | 52.0 | 65.4 |

  The four models are level with each other, and with Rust except on saxpy and triad (1.1-1.2x).
  The triad loop is vectorized, unrolled twice and checks once per call that the three arrays do
  not overlap, which Rust's `&mut` does not need; the rest of that difference was not looked into.
- The C++ port is about twice as slow here as on Linux (82 packed instructions): clang with the
  MSVC standard library does not vectorize most of its loops. That is the port's build, not a
  baseline to compare with.

## Results 2026-11-10: Linux

Release, Ubuntu 24.04 x64, a 4-core cloud VM (Xeon 2.1 GHz, AVX2); main d78c735 with the collector's
allocations declared `noalias` (below). Median of 9 runs after a warm-up, ms; every build prints
the same check values. The machine is shared, so a few percent either way is noise.

| Build | saxpy | triad | stencil | dot | matmul | hash |
|---|---|---|---|---|---|---|
| tslang gc | 85.5 | 93.3 | 97.5 | 93.2 | 23.2 | 44.6 |
| tslang rc | 97.9 | 95.0 | 98.8 | 98.1 | 28.7 | 44.7 |
| tslang none | 88.7 | 93.8 | 97.3 | 93.6 | 23.2 | 43.8 |
| tslang own | 87.1 | 94.7 | 97.3 | 96.5 | 26.7 | 48.0 |
| tslang gc (jit) | 101.2 | 93.4 | 118.6 | 106.9 | 32.6 | 57.2 |
| tslang rc (jit) | 91.4 | 86.9 | 96.4 | 108.2 | 33.3 | 42.0 |
| tslang none (jit) | 84.0 | 88.7 | 104.0 | 104.3 | 22.4 | 46.1 |
| tslang own (jit) | 90.9 | 91.0 | 108.0 | 103.3 | 25.6 | 48.5 |
| Rust | 68.2 | 76.0 | 103.4 | 94.9 | 20.6 | 44.4 |
| C++ (clang) | 69.0 | 75.2 | 107.4 | 93.5 | 30.1 | 42.8 |

- The four memory models are level with each other, and level with Rust and C++ on stencil, dot,
  matmul and hash. On saxpy and triad tslang takes about 1.25x as long as the two ports. All of
  them vectorize these loops for SSE2: an executable targets the baseline x86-64, as the Rust and
  C++ builds do.
- dot is level across all ten rows: a strict floating-point reduction runs one addition at a time
  everywhere. `--fast-reductions` (or `--fast-math`) is what would change it.
- The JIT rows generate the same loops for the host's CPU (below) and carry the compiler's
  start-up. The gc and none objects the JIT caches hold the same number of vector instructions;
  what makes the gc row slower than the none row here was not looked into.

### gc before its allocations were `noalias`

An array is a header holding the pointer to its elements. Under rc, none and own the header and
the elements come from `malloc` and `realloc`, whose results LLVM knows by name to be blocks no
other pointer reaches. Under gc they come from `GC_malloc` and `GC_realloc`, which were declared
without that, so a store to an element might have written the header: every loop loaded the
elements' pointer again on each iteration, and none of them was vectorized. GCPass now declares
the results of the collector's allocation functions `noalias`.

| Build | saxpy | triad | stencil | dot | matmul | hash |
|---|---|---|---|---|---|---|
| tslang gc, d78c735 | 190.5 | 225.3 | 206.9 | 94.1 | 91.2 | 220.4 |
| tslang gc, with `noalias` | 85.5 | 93.3 | 97.5 | 93.2 | 23.2 | 44.6 |

Before the change the gc executable had no packed floating-point instruction; after it, its
optimized LLVM IR has as many vector operations as the none build's. The ray tracer in
`../raytrace` is unchanged by it (gc 123 ms before, 128 ms after, within that run's noise).

### The JIT before and after the optimizer was given the host's CPU

The JIT generates code for the host CPU. Before d78c735 the optimizer's cost model was for a
generic x86-64, so it vectorized for SSE2 and the code generator had nothing wider to emit. The
same benchmark under the release before that change (v0.0-pre-alpha122), same machine and run:

| Build (jit) | saxpy | triad | stencil | dot | matmul | hash |
|---|---|---|---|---|---|---|
| none, alpha122 | 111.5 | 106.8 | 106.6 | 106.4 | 29.9 | 58.6 |
| none, d78c735 | 82.4 | 85.3 | 111.7 | 105.6 | 23.0 | 45.2 |
| rc, alpha122 | 103.9 | 104.0 | 107.5 | 105.1 | 38.4 | 52.6 |
| rc, d78c735 | 86.7 | 84.0 | 97.0 | 104.5 | 32.8 | 50.4 |
| own, alpha122 | 98.4 | 105.0 | 112.1 | 102.3 | 31.7 | 54.3 |
| own, d78c735 | 86.2 | 92.8 | 103.0 | 102.9 | 22.4 | 44.2 |

In the object the JIT caches for `-mm=none`, alpha122 has no instruction on a 256-bit register and
d78c735 has 720. saxpy, triad, matmul and hash are 15-25% faster; stencil and dot do not move
(dot is not vectorized, and stencil's figures are within the noise of each other). Executables are
unchanged by it: they target the baseline CPU unless `-mcpu` says otherwise.
