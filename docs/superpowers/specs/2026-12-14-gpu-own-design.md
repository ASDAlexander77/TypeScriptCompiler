# GPU under `-mm=own` (design)

USER RULINGS (2026-12-14):
- R1: refuse every reference store into a launch's objects.
- R2: gpuBatch keeps only the arrays made outside its function.
- R3: the first stage covers the GPU and the NPU builtins together.

Today every GPU builtin refuses `-mm=own` in MLIRGen ("X is supported under -mm=gc and -mm=rc, not -mm=own"):
gpuLaunch/gpuLaunch2/3, gpuReduce/gpuMin/gpuMax, `@gpu` calls, gpuMap/gpuFilter/gpuFold/gpuSort, gpuShared/gpuLocal,
gpuMatMul, gpuArray/gpuRead, gpuBatch. npuMatMul and npuRun refuse it the same way.

Under `-mm=rc` all of them now work (#1387, #1389, #1393, #1416, #1422). This note shows what each needs under
`-mm=own`, where nothing is counted: every block has one owner, which frees it, and everyone else borrows it.

## What carries over without a decision

- **Kernel bodies.** A kernel is an ordinary function. Its parameters are borrows, and it cannot allocate on the
  CPU's heap (gpu.cpp refuses that in every model). So the own passes have nothing to free in it. The drops they
  do place (none are expected) are stripped from the device module, as rc's counts are.
- **Launch arguments.** A launch reads and writes its arrays and objects, then gives them back before it returns.
  To own that is a call that borrows its arguments and frees nothing. The launch stubs and the runtime entry
  points are C functions, so they get `@nodrops`. Then `gpuLaunch(k, n, this.verts)` lends a field, as
  `strlen(this.text)` does.
- **Results.** `gpuRead`, `gpuMap`/`gpuFilter`/`gpuSort` results and `gpuMatMul`'s result are fresh arrays: owned
  by the receiver, as `new` is (`__own_fresh_result`).
- **gpuShared / gpuLocal.** Their arrays live on the GPU's memory or the thread's stack. They are not the heap's,
  so no drop may reach them. They are constant data to own, like a literal.
- **GpuArray** (`gpuArray<T>(n)`). The handle is a value with one owner. When that owner drops it, the GPU memory is
  freed (`__tslang_gpu_array_release`), as rc's last reference does. Handing it on moves or borrows it by the usual
  rules, and `Shared<GpuArray<T>>` shares it.

## Decisions needed

### R1. A kernel that changes which object a field holds (`a.next = b`, `= null`, `a.xs = b.xs`)

Under own, a field owns what it holds. A kernel cannot move: `a.next = b` leaves `b` with two owners (its old place
and `a.next`), and `a.next = null` drops the old object without freeing it.

1. **Refuse every reference store into a launch's objects (recommended for a first stage).** This is the
   compile-time check rc had before #1416. Fields of numbers still change.
2. **Allow `= null` only.** The copy back frees each object a field gave up, with its class's release routine
   (rc's #1416 table, minus the retains).
3. **Allow it when the result has one owner per object.** The copy back compares the references held before and
   after, across every object it copies. An object no one holds any more is freed. An object now held twice stops
   the program with an error. So swaps, rotations and moves work, and `a.next = b` without clearing `b`'s old
   place is a run-time error.

### R2. gpuBatch: arrays the GPU keeps until the batch ends

The batch keeps each array it launches with on the GPU, and copies it back when the batch ends. Under rc it holds
a reference, but own has none. If the program frees an array inside the batch, its copy back writes freed memory.

1. **An array the batch keeps must be the batch body's borrow (recommended).** An array made outside the batch
   (captured by its function) is kept. An array made inside it is copied in and back by each launch, as
   outside a batch. The compiler tells the two apart at the launch and gives the runtime only the first kind.
2. **The runtime is told when own frees a kept array.** Own's array release would call a runtime hook. That costs
   a check on every array freed by a program that uses gpuBatch.
3. **gpuBatch stays refused under own for now.**

### R3. Scope of the first stage

- **GPU only, NPU later (recommended).** npuMatMul and npuRun follow the same borrow and fresh-result rules, so
  adding them later is small.
- **GPU and NPU together.**

## Stages (once ruled)

1. Launch, reduce, `@gpu` calls, callback builtins, gpuShared/gpuLocal, gpuMatMul, gpuRead, GpuArray, npuMatMul,
   npuRun: the facts above, the refusals lifted, the R1 refusal, and own tests mirroring the rc ones (`test/gpu`,
   `test/npu`).
2. gpuBatch by R2.

Each stage gets one PR. The checks are the GPU programs under gc vs own (same output), a leak probe per stage, and
the own corpus, which must not lose any file.

## Stage 1 as built

- The library's snippets (gpuMap, gpuFilter, gpuFold, gpuSort, gpuMatMul's checks) are generated without their
  internal `__gpuBatch` under own (each launch copies its arrays in and back), and their result is a `let`, which own
  moves to the caller.
- gpuFold under own keeps its two buffers where they are and swaps which one it reads (a flag); its value is a number
  type only. gpuMap to objects is refused under own (each object would need an owner the GPU cannot give).
- gpuSort of objects puts them in order in place (the runtime's `__tslang_gpu_array_permute`), so no element is held
  twice.
- A new GpuArray is the caller's (a declared-owned result, called indirectly as under rc); gpuShared/gpuLocal's
  results are constant data nothing owns.
- R1: in the code a kernel reaches, a store of a pointer is refused unless every object it may write into is the
  kernel's own (an alloca, a GPU global, an array the kernel made).
- Own grows an array written past its end in place; in a module that launches kernels the growth is a function of
  its own (`.array_grow.own.<type>`), which the GPU's code makes its trap as the other models' `.array_grow.<type>`.
- Found on the way: #1425 (a captured array's own push and declaration count taken for a closure's assignment).

## Stage 2 as built

- gpuBatch under own calls `__tslang_gpu_counted` as rc does: the batch keeps only what the launches say, and each
  launch copies everything else in and back (class objects too).
- The function written in a `gpuBatch(...)` call is marked when made (`tslang.gpu_batch_function`). A launch written
  directly in it gives `__tslang_gpu_keep(array)` for each argument that names a variable the function captures,
  declared `const` (its record's `declaredConst`): made outside, it outlives the batch and keeps its array. The
  runtime keeps such an array with no reference.
- A `let` outside is copied by each launch (another array may be put in it, and the old one dropped while the GPU
  holds it), as are arrays made inside the function and those of launches in other functions. That is slower than
  keeping them, but never wrong.
- Found on the way: #1432 (returning a `let` a closure assigned is a second reference under own). Fixed since: the
  return moves the value out of the cell when nothing may read the cell after, so `batch_filter.ts` compiles under own.

## Stage 3 (USER RULINGS 2026-12-15)

The user revised R1 to option 3 and R2 to option 2, and allowed gpuMap and gpuFold to objects of an object type (class
results are refused under every model: #1448).

- **Relinks (R1, option 3).** The R1 refusal in tslang/gpu.cpp is gone. A launch of class objects calls
  `__tslang_gpu_own` and `__tslang_gpu_class` for each class (as rc gives its classes), so the copy back notes each
  changed field. `gpuRelinksOwn` sorts what the changed fields held before and hold now: an object held more often
  than before stops the program, one held less often is freed with its class's release routine, after every object
  is back. A kernel can only write the relinks own's rules allow (`= null`, a destructuring swap, an exchange with a
  local), so a second owner comes only from a race between threads. Statically, a launch stub resolves to its kernel
  (OwnershipSignatureResolve.cpp's `addDefined`): a kernel that only writes numbers frees nothing, one that relinks
  drops the field's old value, and a borrow of the field across the launch is refused.
- **gpuMap / gpuFold to object types.** The own refusal of gpuMap lets an object type through (the copy back makes
  each object into an empty slot of the new array, which owns it). gpuFold's own variant moves its value out of the
  buffer that holds it (`pop`).
- **gpuBatch (R2, option 2).** Under own every launch keeps each array argument (`__tslang_gpu_keep`), and stage 2's
  marking of the batch's function and its consts is gone. tslang/gpu.cpp makes the module's `__tslang_free_block`
  call `__tslang_gpu_freeing` first in a module that keeps arrays; the runtime, in a batch, forgets an array whose
  header or elements are freed (waits for the GPU, frees its copy, copies nothing back). One test of the batch depth
  per free otherwise. A free in a module that keeps no arrays (the default library) is not seen, and under own it
  needs not be (checked 2026-12-15): the default library's generic code (`Map<K, V>`, `Array`'s methods) is made in
  the program's module, whose free is hooked - `tslang/test/gpu/gpu_batch_shared_own.ts` drops 50 kept arrays through
  a `Map<number, Shared<number[]>>`'s `clear` and the batch forgets each; its code of no type parameter takes no plain
  array of the program to keep (what it keeps are strings, `ArrayBuffer`s, JSON values, JSX children); and a typed
  array, a default-library class, is not kept by a batch under own or rc (each launch copies it in and back).
