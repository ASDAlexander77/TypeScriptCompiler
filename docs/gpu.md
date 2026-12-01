# GPU kernels (`gpuLaunch`)

A function marked `@kernel` can run on the GPU, one thread per index. `gpuLaunch(kernel, n, ...args)` runs
`kernel(i, ...args)` for every `i` from `0` to `n - 1` on the GPU, copying the arrays it is given there and back.

```ts
@kernel
function add(i: int, a: number[], b: number[], c: number[]) {
    c[i] = a[i] + b[i];
}

function main() {
    const a: number[] = [1, 2, 3];
    const b: number[] = [10, 20, 30];
    const c: number[] = [0, 0, 0];
    gpuLaunch(add, 3, a, b, c);
    print(c); // [ 11, 22, 33 ]
}
```

The kernel stays an ordinary function too: `add(0, a, b, c)` runs it on the CPU.

It works for executables (`--emit=exe`) and under the JIT (`--emit=jit`), on NVIDIA, AMD and Intel GPUs. No GPU
SDK is needed to compile or to run: the program loads the GPU's driver itself.

## A kernel

- It is a function marked `@kernel`. It returns nothing, and its first parameter is the thread's index (`int`).
- Its other parameters are arrays of numbers (`number[]`, `int[]`) or plain numbers.
- It can do what a function on numbers and arrays does: arithmetic, branches, loops, locals, other functions of
  the program that do the same.
- Of `Math`, it can use `Math.sqrt`, `Math.abs`, `Math.floor`, `Math.ceil`, `Math.trunc`, `Math.round`,
  `Math.sign` and `Math.fround`: each becomes the GPU's own instruction, with JavaScript's results (`Math.round`
  rounds halves up, and gives `-0` for `-0.5`).
- It cannot call what does not run on a GPU: printing, anything that allocates (a string, an object, a new
  array, `push`), the library's other functions (`Math.sin`, `Math.exp`, `Math.pow`, and `Math.min`/`Math.max`,
  whose arguments are an array). The compiler says which call it is:

  ```
  error: gpuLaunch: a kernel calls 'Math.sin' (from 'k'), which does not run on the GPU
  ```

- It cannot read a variable of the program: it is set when the program starts, which the GPU never sees. Pass
  it as an argument instead:

  ```
  error: gpuLaunch: a kernel reads the program's variable 'scale', which the GPU does not share: pass it to the kernel as an argument
  ```

- A write past an array's end, which would grow it on the CPU, stops the kernel with a trap on NVIDIA and AMD.
  On Intel it is undefined.
- `gpuLaunch` needs the default memory model (`-mm=gc`).

## Which GPU

The program carries its kernels compiled for several GPUs, and when it first launches one it uses the first
GPU whose driver loads them: CUDA (NVIDIA), then HIP (AMD), then Level Zero (Intel).

`--gpu-arch` (or `"gpu-arch"` in `tsconfig.json`'s `"tslang"` section) says what to compile for, comma separated:

| | `--gpu-arch` | Compiled to | Run through |
| --- | --- | --- | --- |
| NVIDIA | `sm_75`, `sm_86`, ... | PTX, which the driver compiles for the GPU present (`sm_75` runs on Turing and newer) | the CUDA driver (`nvcuda.dll`, `libcuda.so.1`) |
| AMD | `gfx1100`, ... or a family: `gfx10-3-generic` (RDNA 2), `gfx11-generic` (RDNA 3), `gfx12-generic` (RDNA 4) | a code object for that GPU or family | HIP (`amdhip64_*.dll`, `libamdhip64.so`) |
| Intel | `intel` | SPIR-V, which the driver compiles for the GPU present | Level Zero (`ze_loader.dll`, `libze_loader.so.1`) |

Without `--gpu-arch` it is every one this tslang can compile for: `sm_75`, the three AMD families and `intel`.
A GPU named in `--gpu-arch` that cannot be compiled for is an error; one of the defaults is left out with a
warning. `TSLANG_GPU_ARCH` is read when there is no `--gpu-arch`.

AMD's code object is linked by lld. tslang uses `TSLANG_LLD`, or finds `ld.lld` next to itself, in the HIP SDK
(`HIP_PATH`) or on `PATH`; failing those, the `wasm-ld` next to it, which tslang's package has (it is the same
lld).

When the program runs:

- `TSLANG_GPU=hip,cuda` tries those drivers, in that order, instead (`cuda`, `hip`, `level-zero`).
- `TSLANG_GPU_VERBOSE=1` prints the one chosen: `tslang gpu: running the kernels through cuda (sm_75)`.
- With no GPU to run them, it says why for each one and stops:

  ```
  tslang gpu: no GPU here runs the program's kernels, built for: sm_75 gfx10-3-generic gfx11-generic gfx12-generic intel
    cuda: the NVIDIA driver (nvcuda) is not installed
    hip: the AMD HIP runtime (amdhip64) is not installed
    level zero: no Intel GPU (Level Zero finds no GPU device)
  ```

`TSLANG_GPU_DUMP=<path>` writes each GPU's code, as compiled, to `<path>.<arch>`.

## What a launch costs

Each launch copies its arrays to the GPU and, of those the kernel may write, back: the compiler sees which
arrays a kernel only reads (directly or through the functions it calls), and those are not copied back. An
array the kernel only writes is still copied in, since it may not write every element.

`TSLANG_GPU_PROFILE=1` prints where each launch's time goes. Adding two arrays of a million numbers on an RTX
5080:

```
tslang gpu: __gpu_add n=1000000: start 0.005 ms, in 2.697 ms (24.0 MB), kernel 0.024 ms, out 1.294 ms (8.0 MB)
```

The first launch also starts the driver and has it compile the kernels (about 100 ms there). As the numbers
show, a small kernel costs far less than moving its data: the GPU pays off for work that does much more per
element than this, or (not yet possible) for data that stays on it between launches.

## Numbers on the GPU

`number` is a 64-bit float. Most NVIDIA cards run those at a fraction of their 32-bit speed, and most Intel
GPUs cannot run them at all: on those, a kernel on `number[]` is refused when it is loaded, with the driver's
reason. A kernel on `int[]` does not need them.

## What has been run

The NVIDIA path runs on an RTX 5080, as executables and under the JIT. The AMD and Intel ones are checked as
far as their compiled code goes (the AMD code object's kernel table, the SPIR-V by `spirv-val`): neither has
been run on its GPU yet. The test suite compiles a kernel for every GPU there is a backend for, and checks the
errors (`tslang/test/gpu`). Running ones, which need a GPU: `tslang/test/gpu/gpu_add_arrays.ts`,
`gpu_saxpy_table.ts`, `gpu_add_ints.ts`, `gpu_math.ts`, `gpu_copy_back.ts`.

## Not yet

- `Math.sin`, `Math.exp`, `Math.pow` and the like, and `Math.min`/`Math.max`, inside a kernel.
- Arrays that stay on the GPU between launches: every launch copies each array there (and back, if written).
- 2D and 3D launches, shared memory, barriers, atomics.
- Typed arrays (`Float32Array`) as arguments.
