# A downloaded language model on the NPU and the GPU

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), a chat model of 135 million
weights with the design of Llama, read from its Hugging Face files and run on an Intel NPU, or an NVIDIA, AMD or Intel
GPU, by TypeScript alone.

```
> chat smollm2 "What is the capital of France?" --npu --gpu
The capital of France is Paris.
NPU: read 37 tokens in 84 ms, wrote 7 in 122 ms, 17.4 ms a token
GPU, f32: read 37 tokens in 4 ms, wrote 7 in 13 ms, 1.9 ms a token; it would have written 7 of them
```

It is a small model: it writes fluent text, and is often wrong or repeats itself.

| file | |
|---|---|
| `weights.ts` | reads a `.safetensors` file of bfloat16 numbers |
| `tokenizer.ts` | text to tokens and back (byte-level BPE), from `tokenizer.json` |
| `model.ts` | the model on the CPU, in `f32` |
| `npu.ts` | the model on the NPU, in `f16` ([npu.md](../../../npu.md)) |
| `gpu.ts` | the model on the GPU ([gpu.md](../../../gpu.md)) |
| `matrix.ts` | its weights in `f32`, `f16` or 4 bits, and their products |
| `chat.ts` | asks the question |

## Run it

It needs a tslang newer than `v0.0-pre-alpha158`, which has no `NpuArray` (with alpha158, use
[its copy of this folder](https://github.com/ASDAlexander77/TypeScriptCompiler/tree/v0.0-pre-alpha158/docs/how/examples/npu-chat)),
an Intel NPU (AI Boost) or a GPU, with its driver, and two files of the model (Apache 2.0 licence, 271 MB), in a folder
`smollm2`:

```
curl -L --create-dirs -o smollm2/model.safetensors https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors
curl -L --create-dirs -o smollm2/tokenizer.json https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/tokenizer.json
tslang --emit=exe --opt chat.ts
chat smollm2 "What is the capital of France?"
```

Or without making an executable (with a tslang newer than `v0.0-pre-alpha159`; `--` comes before arguments that start
with `-`):

```
tslang --opt chat.ts -- smollm2 "What is the capital of France?" --gpu
```

`--npu`, `--gpu`, `--gpu-f16`, `--gpu-q4` and `--cpu` after the question say what runs it: the NPU when none is named. With more than one, the
first writes the answer, and each other is given the same tokens, is timed, and says how many of them it would have
written itself.

The first run of all waits a few seconds while the NPU's driver compiles the graphs; they are kept on disk. The program
takes about 1.2 GB of memory on the NPU, 1.8 GB on the GPU. A question and its answer are 255 tokens at most (`places`
in `npu.ts`).

For "Explain in a few sentences why the sky is blue, and why it is red at sunset.", with a Core Ultra 9 285K:

| | reads 49 tokens | writes a token |
|---|---|---|
| RTX 5080 | 4 to 5 ms | 1.7 ms |
| the 285K's NPU | 65 to 98 ms | 17 ms |
| the 285K's integrated GPU (`TSLANG_GPU=level-zero`) | 421 ms | 32 ms |
| the 285K's CPU, one thread | 2500 to 2700 ms | 54 to 58 ms |

The RTX 5080 and the integrated GPU write the same 81 tokens, and the CPU would have written all 81 of the RTX 5080's. The
NPU, in `f16`, picks another word in one place and writes 88; the GPU would have written 87 of those. The CPU's code is
plain loops on one thread, so a tuned library on all cores is faster than that. It has not been run on an AMD GPU.

## How it runs on the NPU

A layer is 7 `npuRun` calls one after another, which the runtime makes one graph. The weights are inputs, so one graph
serves all 30 layers. They are `NpuArray`s ([docs/npu.md](../../../npu.md)): in memory the NPU reads itself, and not
copied at each call, which took most of as long again (a token took 15 ms more). A prompt is read 32 tokens at once,
by another such graph; an answer is written a token at a time, and each needs all 270 MB of weights once, however many
are read together. That is why reading is so much faster.

Three things a model in `f16` needs:

- **Large numbers.** The first token's numbers reach 26000 in the later layers, and their squares are past 65504, the
  largest `f16`. So the normalization divides by the row's largest number before it squares. It divides by 64 before
  that: the NPU multiplies by the divisor's reciprocal, which is 0 for a divisor over 16384.
- **No reshapes before a `*` or `+` of two arrays**, where the runtime has to cut the graph. A head's numbers are turned
  by its token's place in pairs, the first half with the last: the weights are split in those halves once, when they are
  loaded, so that no slice is needed.
- **A fixed size.** The keys and values of 255 earlier tokens are always given, and a mask hides those not there yet.
  They are `NpuArray`s too: after each layer `npuWrite` puts the new token's into its place, where copying all of them
  at every call took 1 to 2 ms more a token.

## How it runs on the GPU

A layer is four products (`gpuMatMul` in `f32`) and six launches of five kernels, and all they read and write are `GpuArray`s: a
token copies its number to the GPU and how likely each token is to come next back, and nothing else. None of what the NPU
needs is needed here: the numbers computed are `f32`, and a kernel reads as many earlier tokens as there are, so a prompt is read in
one go, however long it is.

- **Products joined.** The queries, keys and values are products of the same numbers, and so are a network's two halves.
  Their weights are put one after another, and each is one product: the GPU starts 10 pieces of work a layer, not 13.
  With small kernels, starting them is a large part of the time.
- **Attention in blocks.** A block of 256 threads scores 64 earlier tokens for one head of a token, 4 threads for each.
  Then 4 blocks a head mix the values by those scores, and each makes 16 of the head's 64 numbers.
- **Many reads before a sum.** A model's weights, keys and values do not fit the GPU's caches, and a thread that adds
  up `a[i] * b[i]` waits for the memory once for each number. The kernels read 8 numbers into constants and then add
  them up: one wait. That alone took attention from 0.9 ms of a token to 0.4.
- **Neighbours side by side.** The keys are kept token by token, as a thread reads one token's 64. The values are kept
  number by number, as a thread reads one number of 16 tokens.
- **Work for every core.** A block runs on one of the GPU's cores, and a head was one block once: 9 of an RTX 5080's 84
  cores read all the keys and values, and the longer the text, the longer a token took. In more blocks attention is a
  launch more a layer, and a token takes 0.15 to 0.2 ms less.
- **Timed in place.** A kernel launched again and again finds its numbers in the cache, and looked twice as fast as in
  a token. Leaving it out of the token, and taking the difference, shows what it costs.
- **No 64-bit steps.** A number written in a kernel is a `number`, so the constants are `float`s of their own first,
  and so is what `Math.exp` gives: `1 + Math.exp(x)` is computed in 64 bits.

### Weights in 16 and 4 bits

`--gpu` keeps the weights in `f32`, `--gpu-f16` in `f16`, and `--gpu-q4` in ggml's Q4_0, the simplest of llama.cpp's
4-bit formats: 32 weights share a scale, and each is a number of 0 to 15. The packed numbers are ggml's own, bit for
bit. `gpuMatMul` takes neither, so `matrix.ts` has kernels for them: a warp of 32 threads is a row of the weights, and
its lanes read neighbours. (So they need warps of 32, as NVIDIA's GPUs have: on Intel's, of 16, the program says so
and stops.) A prompt's tokens share a reading of the weights, 8 at a time.

| the question above, RTX 5080 | weights | reads 49 tokens | writes a token |
|---|---|---|---|
| `--gpu` | 538 MB | 4 to 5 ms | 1.5 ms |
| `--gpu-f16` | 269 MB | 9 to 10 ms | 1.2 ms |
| `--gpu-q4` | 84 MB | 9 to 10 ms | 1.2 ms |

In `f16` it writes the same 81 tokens as in `f32`. In 4 bits it writes
another answer, as llama.cpp does with this model in Q4_0.

A token is 303 launches, and starting one costs the CPU 8 to 9 us on Windows, a kernel of one line too. The runtime
replays launches that repeat as CUDA graphs ([gpu.md](../../../gpu.md#launches-that-repeat)); with
`TSLANG_GPU_GRAPHS=0`, or a tslang without them, a token takes 3 ms in `f32`. llama.cpp replays them too, and on the
same GPU writes a token in 1.4 ms in `f32` and 1.1 in F16, and in Q4_0.
