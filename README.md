# TypeScript Native Compiler

Powered by [![LLVM|MLIR](https://llvm.org/img/LLVM-Logo-Derivative-1.png)](https://llvm.org/)

Developed by [![Claude Code](https://img.shields.io/badge/Claude-Code-D97757?logo=claude&logoColor=white)](https://claude.com/claude-code)

[![Donate](https://img.shields.io/badge/Donate-PayPal-green.svg)](https://www.paypal.com/donate/?hosted_button_id=BBJ4SQYLA6D2L)
[![Test Build (Windows)](https://github.com/ASDAlexander77/TypeScriptCompiler/actions/workflows/cmake-test-release-win.yml/badge.svg)](https://github.com/ASDAlexander77/TypeScriptCompiler/actions/workflows/cmake-test-release-win.yml)
[![Test Build (Linux)](https://github.com/ASDAlexander77/TypeScriptCompiler/actions/workflows/cmake-test-release-linux.yml/badge.svg)](https://github.com/ASDAlexander77/TypeScriptCompiler/actions/workflows/cmake-test-release-linux.yml)

A native ahead-of-time (AOT) and JIT compiler for **TypeScript**, built on **LLVM/MLIR**.
It compiles `.ts` files directly to native executables, shared libraries and WebAssembly, or runs
them on the fly via a built-in JIT — no Node.js or JavaScript runtime required.

**Targets:** Windows, Linux, Android (`arm64-v8a`, `armeabi-v7a`, `x86_64`), WebAssembly (`wasm32`, `wasm64`).

**Accelerators:** the same TypeScript runs on **NVIDIA, AMD and Intel GPUs** and on the **Intel NPU** (AI Boost), with no
SDK, CUDA or OpenVINO to install: a language model downloaded from Hugging Face writes a token in 1.7 ms on an RTX 5080,
and matrix products reach 35 TFLOPS, in the range of cuBLAS. See [GPU and NPU](#gpu-kernels).

## Contents

- [Quick start](#quick-start)
- [Memory models](#memory-models)
- [GPU kernels](#gpu-kernels)
- [NPU graphs](#npu-graphs)
- [Documentation](#documentation)
- [Showcase: native_ts_graphics](#showcase-native_ts_graphics)
- [Community](#community) · [Code signing policy](#code-signing-policy) · [License](#license) · [Contributing](#contributing)

## Quick start

Download `tslang` from [Releases](https://github.com/ASDAlexander77/TypeScriptCompiler/releases/),
or [try it on Compiler Explorer](https://godbolt.org/#z:OYLghAFBqd5TKALEBjA9gEwKYFFMCWALugE4A0BIEAZgQDbYB2AhgLbYgDkAjF%2BTXRMiAZVQtGIHgA4BQogFUAztgAKAD24AGfgCsp5eiyagiATwAO2JalIELRcisaoiBIdWaYAwunoBXNiYQACZyLwAZAiZsADlAgCNsUhAAZh5yC3QlYncmXwCg0Mzs3KEomPi2JJT0p2wXNyERIhZSIgLA4LDnbFc8lraiCrjE5LSMpVb2zqKe6eHo0erx9IBKJ3R/UlROLhYEqdIWVwBqVCMlJVOAEWwLIY5hU4BSAHYAIRetAEFT//OQiO/lcZAgFn8CXoBFQp1YHBApyO0WAa1en3eN2%2BP2xANOFjswli7GwEDWiIAbugCJh0V9fni8QTokQIC8QiE7g92k8iHCSYj2SFXiEPqciEgCEoAHTw7BrF6pel/AGY7G4gEHI4nPnM4QAWWw2DcJjJlOpmEVYoA9NbTmx/FNTklTgQ2BZGLzsLToqccHYKd7zpcVEp1W8sb9sRcWFdTj9UBh/MIUVzHsw%2Bdh1EQvNc0zyM3SNf8MExgaDSGSiwzGf8lP4rJWhQmkymTKdjLSfv5CCbgEKFUrTrbAWWiKQQSRSNdff6CIHaTGrtZ7Y6%2BeJ6PQkQ3kmTi%2BjIzia/89URDcaUWbTlSadWVbXT2yOQAVJDYeOJrZt4C3e7p54cMa1zYCcSCnPqQiYCwZgdnyPBaOw0oDla%2B5qlGx6nMAzDJCwOYAEr3GQRBKFeN60u8yq1iehKskKADi2HHH2HafsmzGkIR7QytKSEcoOlGqhG4aHtiNDJv0Qj2iw0RVhR%2B6MHyODckQvKIvmKkZlaw52ugADW4roOcHG4e%2BLCnBxNDJMwuwGR2TAdoc446uKljYPuSn/nyio3HC2AAO4fq2fbqbye5DiOem2bYIE5nZtKxjkwD2WZTBCAAtFqTlnPWCRLmGGEeQWwjSqexIcGFAn/IVGnFae559hV%2B62tVvLSlhMRMdgBFZFxFXaacySkGQiItYWUpwugfLoDQLlWIFX7BX%2BRWOOcxipXyJy7HG7U4fhnHEcJXAbPQ3AAKz8MEXA6OQ6DcM%2BrliHYDinMSbiBkiWw7O%2B7LpPwRDaEdGy6WkqTSqk4MQ5DkMAGyGNwAAs/BsCAbzw2DqTSJjqTw/DbzQ1oWjw%2BQl3XbdXD8EoIBaOQ/1XUd5BwLAKBZn0/hTpQ1BtMASiqMYDQiEg6B%2BZdfDkBg7oMLheS8zE9AC0LJP8OLFgMOMxGoAA%2BloWsa6kp0a8AqBi%2BgEuMKQZV7ErJsq2bADybPy8LAPhOofQ/KQ3PcPwLOoC0hCXfwgjCGIEicDwRNB4oKgaM7%2BgZEYJggOYVg2E9jjQoc8AbOgDh5JT5M3YGpB2DglOQBsSifbsBhTP7Mv84LTu8PwfnHBY3B8MdZ0Xc7ZO4K7qBs2Qpz3VYj32Hyr3zu%2Bvim8kpxaNKi8EtgeunAAUgAks%2BpwQHR3hohAo/YOPz1T4G5CnPgxDDz9PBrH9ANrBsb4sP61Bd1wiPkMjISndK0NoY8GAdDU6p0QipAAJyQKAcTXuXsnBUxpk/IGaR/4Yz1uAngeNIHYLeG8OGXBUg9zpjdBBtMdAbEZsgNA1tVYUCoBAZW9Ck42B1trPWBsjY4ApDCbAAA1Ag/lbZWBFoHBgOZpzUASM7BI0Q2hmA7vwORrBSBmFtgkXQfRaai3FryW2TB6CKNITgBI/hgDeAkPQfOoscBsGMMASQJiCAcX6IGfO10fZsz2KLFkDRnYZ2OGo3wOBnbjjdEojYNAjDc0EcI0RSi5DBw3GHCO8hlBqE0KQuOhgHFJ1cqnCehgCCZ3LjdXOQIEHoCLiXawWd6iNDyJ4JgPg/BdAMJEJYVQagGCyDkJo%2BQ2lFAyH0soTARjdPGJMBo2iBgLFmMEaZjTmgLAmWMFIkx5lDMWU4VZXT1lSArlXMOn9zpwNIWTEeD1bATxelLd6s8bbz0XsvDia8t47z3gfXe18pwinWI/Omz9yCv3fmScgwN0jShCNIdI4d4bSEgajRFWhZAnS/iQ0mCDKbUwofTahEAUAuI5kwuhZsLZ3WuWnO5b0Z5kueUvEqbzTob23rvfeD9wi9jIDSAwkcQ6SHDkkqOmTY41xmRJYIEAvALI6S0tZKwNklH6XkWVIzSgDIVT0pZsyVlDDVQ03VTBBjtC1VM3Z%2Brtk1z2ZUA598aYcWwLyrQpzMX8DJhECI/D9SnE3nhU4cS/Lz2PqfSe9y6Vz1IAvRlK93lsq%2BYfX5t8IEZFOI8%2Bh/z76Asoag8G6MoYFtSIQ7%2BisyEFxxcgoFn8QhurLdmwG5Ai45A8PDIAA%3D%3D).

File `hello.ts`:

```typescript
function main() {
    print("Hello World!");
}
```

Run it with the JIT:

```bat
tslang hello.ts
```

Or compile it to an executable (on Linux add `--relocation-model=pic`):

```bat
tslang --emit=exe hello.ts
hello.exe
```

```text
Hello World!
```

Start a new project:

```bat
tslang --new Test1
```

creates a Visual Studio Code project with a `tsconfig.json`, which also holds tslang's options (`"tslang": { "mm": "rc" }`),
so `tslang` with no arguments in that folder runs it. `tslang --emit=check hello.ts` reports a build's errors and warnings
without building, and the [VS Code extension](editors/vscode/README.md) shows them while you type.

```bat
tslang --cmake Test1
```

creates a CMake project for mixed C++/TypeScript (see [What's new](docs/whats-new.md) for building it).

More in [Running and compiling programs](docs/running.md): a larger example, the project file, the JIT cache,
debugging JIT code with GDB, and the environment variables the linker uses.

## Memory models

How heap memory is managed is selected with `-mm=`:

| flag | | |
| --- | --- | --- |
| `-mm=gc` | garbage collection (Boehm) | the default |
| `-mm=rc` | reference counting - freed as soon as the last reference goes, no collector, no `libgc` | **does not collect reference cycles** |
| `-mm=none` | nothing is ever freed | short-lived programs |
| `-mm=own` | single ownership inferred at compile time, like Rust's borrow checker - no collector, no counting | **in development**; ownership that cannot be proven is a compile error |

See [memory-models.md](docs/memory-models.md) and the [`-mm=own` guide](docs/own-memory-model.md).

`-mm=own` is Rust-style ownership: the compiler decides at compile time where each object is freed,
so a program runs with no collector and no reference counts, and its speed is close to Rust's
(release builds, ms, lower is better):

| benchmark | `-mm=own` | Rust | C++ (clang -O3) |
| --- | --- | --- | --- |
| ray tracer, classes and `switch` (Rust: enums and `match`; Linux) | 50 | 50 | |
| ray tracer, interfaces and closures (Rust: plain values; Windows) | 76 | 56 | 52 |
| array loops: matmul / hash (Linux) | 26.7 / 48.0 | 20.6 / 44.4 | 30.1 / 42.8 |

Written with every object in an `Rc` (a `shared_ptr` in C++), as code that shares objects freely must be,
the interface ray tracer takes 500 ms in Rust and 834 ms in C++. The details, the machines and the
other models are in [Performance](docs/performance.md).

Loops over arrays and typed arrays are vectorized, and run ahead of Node.js 26 on most forms (`-mm=gc`, one
Windows PC, 4096 elements 20,000 times, ms):

| loop | tslang | Node |
| --- | --- | --- |
| `o[i] = a[i] + b[i] * r`, Float64Array | 18 | 42 |
| sum of an Int32Array | 4 | 30 |
| `if (a[i] > m) m = a[i]` | 10 | 22 |
| `o[i] = Math.floor(a[i])` into an Int32Array | 19 | 49 |
| in-place reverse of `number[]` | 11 | 15 |
| `a.filter(x => x > 0).map(x => x * 2).reduce((s, x) => s + x, 0)` | 3 | 20 |
| `some` + `every` over `number[]` | 31 | 33 |
| binary search in an Int32Array | 38 | 26 |

`--mcpu=native` lets them use the wider vectors of the PC they are compiled on. More in
[Performance](docs/performance.md).

## GPU kernels

A function marked `@gpu` or `@kernel` runs on the GPU, one thread per index, on NVIDIA, AMD and Intel GPUs,
both from executables and from the JIT. No GPU SDK is needed to compile or to run: the program loads
the GPU's driver itself.

```typescript
@gpu
function add(i: int, a: number[], b: number[], c: number[]) {
    c[i] = a[i] + b[i];
}

function main() {
    const a = [1.0, 2.0, 3.0];
    const b = [10.0, 20.0, 30.0];
    const c = [0.0, 0.0, 0.0];
    add(3, a, b, c);
    console.log(c); // [ 11.0, 22.0, 33.0 ]
}
```

What a kernel and the GPU library can do:

- **Kernels in plain TypeScript:** classes with virtual methods, objects the kernel makes, recursion (inlined),
  `Math` and `Math.random`, `console.log`, and arrows that use the program's variables.
- **Grids, blocks and warps:** 2-D and 3-D launches, shared memory and barriers, per-thread arrays (`gpuLocal`),
  warp shuffles and votes, `Atomics`.
- **A library with no kernel to write:** `gpuMatMul`, `gpuReduce`/`gpuMin`/`gpuMax`, `gpuScan`, `gpuSort`, and
  callbacks: `gpuMap`, `gpuFilter`, `gpuFold`, sorting by a compare.
- **Data that stays on the GPU:** `GpuArray<T>` lives there across launches (`gpuWrite` updates a part of it),
  `gpuBatch` keeps a function's arrays there, and launches can run without waiting.
- `float`, `number`, `int` and `f16`, under `-mm=gc` and `-mm=rc`, and under `-mm=own` with a few limits.

| On an RTX 5080 | |
| --- | --- |
| `gpuMatMul`, `float` 4096³ | 31 to 35 TFLOPS (cuBLAS: 27 to 42) |
| The interface ray tracer, one thread per pixel (`rtbench_gpu.ts`), 512x512 | 1.4 ms (the same code on the CPU: 256 ms) |
| [SmolLM2-135M](docs/how/examples/npu-chat/README.md), a chat model from Hugging Face, in `f32` | 1.7 ms a token |

On an RX 7900 XTX `gpuMatMul` does 18 to 20 TFLOPS, and it runs on Intel's integrated GPUs too. See
[GPU kernels](docs/gpu.md) for all of it.

## NPU graphs

`npuRun` runs an arrow on an Intel NPU (AI Boost) as one graph: matrix products, convolutions, pooling,
normalizations, attention and element-wise math, in `f16`. The compiler turns the arrow into the graph's operations,
and the runtime compiles that graph for the inputs' shapes once, through the NPU's Level Zero driver (no OpenVINO),
and runs it again on each call.

```typescript
function main() {
    const x: f16[] = [1, 2, 3, 4, 5, 6];  // 2 x 3
    const w: f16[] = [1, 0, 0, 1, 1, 1];  // 3 x 2
    const b: f16[] = [0.5, -10];
    const y: f16[] = [0, 0, 0, 0];
    const total: f16[] = [0];
    // one graph, two results: a layer, and the sum of its input
    npuRun([y, total], (x, w, b) => [npuRelu(npuMatMul(x, w) + b), npuSum(x, [0, 1])], [x, 2, 3], [w, 3, 2], [b, 2]);
    console.log(y);     // [ 4.5, 0, 10.5, 1 ]
    console.log(total); // [ 21 ]
}
```

A function marked `@npu` runs on it by being called, as an `@gpu` one does on the GPU: `n` elements, one graph.

```typescript
@npu
function blend(i: int, a: f16[], b: f16[], out: f16[], scale: number) {
    out[i] = a[i] > 0 ? a[i] * scale + b[i] : b[i];
}

function main() {
    const a: f16[] = [1, -2, 3];
    const b: f16[] = [4, 5, 6];
    const out: f16[] = [0, 0, 0];
    blend(3, a, b, out, 1.5);
    console.log(out); // [ 5.5, 5, 10.5 ]
}
```

What runs on the NPU:

- **Graphs of operations** (`npuRun`): matrix products, batches of many matrices, convolutions, pooling,
  normalizations, attention, reshapes, transposes, slices and element-wise math. Calls one after another become one graph.
- **Element-wise kernels** (`@npu`, or `npuLaunch` of a `@kernel`): each becomes one graph. Its `if`s become selects, and its loops and
  the functions it calls are inlined. It may read its neighbours (`x[i - 1]`), use its index as a value
  (`i % w`), and gather through index arrays (`x[idx[i] + k]`).
- **Data that stays on the NPU:** `NpuArray` keeps a model's weights in the NPU's memory, and `npuWrite` updates a part.
- **Whole models:** a [small transformer](docs/how/examples/npu-adder/README.md) trained in TypeScript and run on
  the NPU, and [SmolLM2-135M](docs/how/examples/npu-chat/README.md), a language model downloaded from Hugging Face.

The same chat model, written in TypeScript alone, on a Core Ultra 9 285K and an RTX 5080:

```
> chat smollm2 "What is the capital of France?" --npu --gpu
The capital of France is Paris.
```

| | reads 49 tokens | writes a token |
| --- | --- | --- |
| RTX 5080 | 4 to 5 ms | 1.7 ms |
| the 285K's NPU | 65 to 98 ms | 17 ms |
| the 285K's integrated GPU | 421 ms | 32 ms |
| the 285K's CPU, one thread | 2500 to 2700 ms | 54 to 58 ms |

On the 285K the NPU does `f16` 4096³ products at 2.2 TFLOPS, 8 to 10 times the integrated GPU's `float` products,
and 32 batched 128³ products in one graph in about 1 ms. See [NPU graphs](docs/npu.md) for every operation,
`npuMatMul`, `npuLaunch`, and comparisons with the GPU.

## Documentation

| Topic | Page |
| --- | --- |
| **Limits, and differences from Node: read before porting a program** | [docs/limitations.md](docs/limitations.md) |
| Running with the JIT, compiling executables, debugging JIT code | [docs/running.md](docs/running.md) |
| Android: cross-compiling and building the runtime libraries | [docs/android.md](docs/android.md) |
| WebAssembly | [docs/wasm.md](docs/wasm.md) |
| Memory models (`gc`, `rc`, `none`) | [docs/memory-models.md](docs/memory-models.md) |
| The `-mm=own` single-owner model | [docs/own-memory-model.md](docs/own-memory-model.md) |
| How ready `-mm=own` is | [docs/own-readiness.md](docs/own-readiness.md) |
| Benchmarks against Rust and C++ | [docs/performance.md](docs/performance.md) |
| C and C++ bindings with `tsbindgen` | [docs/tsbindgen.md](docs/tsbindgen.md) |
| Calling C++ classes (`@cpp`) | [docs/cpp-classes.md](docs/cpp-classes.md) |
| JSX in `.tsx` files: elements as calls of your own factory | [docs/jsx.md](docs/jsx.md) |
| GPU kernels (`@kernel`, `gpuLaunch`), matrix products (`gpuMatMul`) and arrays kept on the GPU (`GpuArray`) on NVIDIA, AMD and Intel GPUs | [docs/gpu.md](docs/gpu.md) |
| NPU graphs: matrix products, convolutions, pooling, attention and element-wise math (`npuMatMul`, `npuRun`), element-wise kernels (`npuLaunch`) and arrays kept on the NPU (`NpuArray`); Intel AI Boost through Level Zero | [docs/npu.md](docs/npu.md) |
| Models in TypeScript: a [language model from Hugging Face](docs/how/examples/npu-chat/README.md) on the NPU and the GPU, a [transformer trained and run on the NPU](docs/how/examples/npu-adder/README.md) | [docs/how/examples](docs/how/examples) |
| Errors and warnings in VS Code while you type | [editors/vscode](editors/vscode/README.md) |
| `.ts` files in a Visual Studio C++ project (build customization) | [docs/VisualStudio/CustomTool](docs/VisualStudio/CustomTool/README.md) |
| Building the compiler from source | [docs/building.md](docs/building.md) |
| The numbers of tslang's errors and warnings, `tslang(N)` | [docs/diagnostic-codes.md](docs/diagnostic-codes.md) |
| Code signing policy of the Windows programs | [docs/code-signing.md](docs/code-signing.md) |
| What's new and roadmap | [docs/whats-new.md](docs/whats-new.md) |
| JavaScript built-in objects library | [Default Library repo](https://github.com/ASDAlexander77/TypeScriptCompilerDefaultLib/) |
| How-to guides and more | [Wiki](https://github.com/ASDAlexander77/TypeScriptCompiler/wiki) |

## Showcase: native_ts_graphics

**[native_ts_graphics](https://github.com/ASDAlexander77/native_ts_graphics)** is a set of 25
real-time 3D graphics samples — TypeScript ports of NVIDIA's [Donut](https://github.com/NVIDIA-RTX/Donut)
samples on **Direct3D 12** and **Vulkan**, from `basic_triangle` to ray tracing, meshlets and work
graphs — compiled to native code with tslang. `.ts` files are a first-class CMake language
(`TSLANG`) linked with the C++ framework through a C interop layer, and the samples run on
**Windows** and **Android**.

## Community

- [GitHub Discussions](https://github.com/ASDAlexander77/TypeScriptCompiler/discussions) (preferred)
- [![Join the chat at https://gitter.im/ASDAlexander77/TypeScriptCompiler](https://badges.gitter.im/Join%20Chat.svg)](https://gitter.im/ASDAlexander77/TypeScriptCompiler?utm_source=badge&utm_medium=badge&utm_campaign=pr-badge&utm_content=badge) (legacy)

## Code signing policy

The Windows programs are not signed yet; the project is being prepared for signing by
[SignPath Foundation](https://signpath.org/). What is signed, by whom, and what tslang sends over the network (nothing
you did not ask for): [Code signing policy](docs/code-signing.md).

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

## Contributing

Issues and pull requests are welcome. See the
[Wiki](https://github.com/ASDAlexander77/TypeScriptCompiler/wiki) for documentation,
build notes, and how-to guides.
