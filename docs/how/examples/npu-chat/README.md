# A downloaded language model on the NPU

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), a chat model of 135 million
weights with the design of Llama, read from its Hugging Face files and run on an Intel NPU by TypeScript alone.

```
> chat smollm2 "What is the capital of France?"
The capital of France is Paris.
NPU: read 37 tokens in 84 ms, wrote 7 in 122 ms, 17.4 ms a token
```

It is a small model: it writes fluent text, and is often wrong or repeats itself.

| file | |
|---|---|
| `weights.ts` | reads a `.safetensors` file of bfloat16 numbers |
| `tokenizer.ts` | text to tokens and back (byte-level BPE), from `tokenizer.json` |
| `model.ts` | the model on the CPU, in `f32` |
| `npu.ts` | the model on the NPU, in `f16` ([npu.md](../../../npu.md)) |
| `chat.ts` | asks the question |

## Run it

It needs a tslang newer than `v0.0-pre-alpha158`, which has no `NpuArray` (with alpha158, use
[its copy of this folder](https://github.com/ASDAlexander77/TypeScriptCompiler/tree/v0.0-pre-alpha158/docs/how/examples/npu-chat)),
an Intel NPU (AI Boost) and its driver, and two files of the model (Apache 2.0 licence, 271 MB), in a folder
`smollm2`:

```
curl -L --create-dirs -o smollm2/model.safetensors https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/model.safetensors
curl -L --create-dirs -o smollm2/tokenizer.json https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/tokenizer.json
tslang --emit=exe --opt chat.ts
chat smollm2 "What is the capital of France?"
```

The first run of all waits a few seconds while the NPU's driver compiles the graphs; they are kept on disk. The program
takes about 1.2 GB of memory. A question and its answer are 255 tokens at most (`places` in `npu.ts`).

`--cpu` after the question answers it on the CPU as well, and compares. On a Core Ultra 9 285K, for "Explain in a few
sentences why the sky is blue, and why it is red at sunset.":

| | NPU | CPU, one thread |
|---|---|---|
| reads 49 tokens | 80 ms | 2517 ms |
| writes 88 tokens | 1440 ms (16 ms each) | 4714 ms (54 ms each) |

The CPU would have written 87 of the 88 tokens. The CPU's code is plain loops on one thread, so a tuned library on all
cores is faster than that.

## How it runs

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
