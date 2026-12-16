# A small transformer on the NPU

A language model of 38544 weights that adds two numbers of up to 3 digits, trained and run by TypeScript alone. It
reads `347+085=` and writes the sum a digit at a time, the last digit first (`2340` for 0432), so that each digit needs
only the two above it and a carry.

| file | |
|---|---|
| `model.ts` | the model on the CPU: 2 layers of causal attention (4 heads, 48 wide) and a relu network of 96, each after a layer normalization |
| `train.ts` | trains it on the CPU, with gradients written by hand and Adam, and prints the weights |
| `weights.ts` | what it printed |
| `run.ts` | the same model on the NPU as 6 `npuRun` calls, which the runtime makes one graph ([npu.md](../../../npu.md)) |

## Run it

It needs an Intel NPU (AI Boost) and its driver; nothing else is installed.

```
tslang --emit=exe --opt run.ts
run
```

```
982 + 949 = 1931
126 + 531 = 657
...
right: 1024 of 1024 sums it never saw in training
NPU: 353.05 ms for 1024 sums
CPU, one thread: 1236 ms; 1024 answers the same
```

That is a Core Ultra 9 285K. Each sum takes 4 runs of the network, one for each digit, and a run takes 64 sums at
once. The times include making the inputs and choosing the digits, on the CPU.

The first run of all waits about 6 s while the NPU's driver compiles the graph; it is kept on disk, and later runs load
it in a fraction of a second. A bigger batch waits no longer: the runtime compiles the graph for 64 sums and runs it
for each 64 of them ([Batches of many matrices](../../../npu.md#batches-of-many-matrices)).

## Train it

```
tslang --emit=exe --opt train.ts
train > weights.ts
```

2000 updates of 64 sums take about 2 minutes on one CPU thread. A tenth of all sums (those with
`(a * 7 + b) % 10 == 3`) are never trained on, and are what it is tested with: 99.95% of 2000 such right.
In PowerShell 5, write the file as UTF-8: `train | Out-File -Encoding utf8 weights.ts`.
