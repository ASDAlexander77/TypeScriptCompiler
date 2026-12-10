# String append builder: `s += x` in place

Date: 2026-12-10. Issue: GitHub ASDAlexander77/TypeScriptCompiler#1144 (the game port) and string-heavy programs
in general. Status: design, approved 2026-12-10.

## Intent

A string is a bare NUL-terminated `char*` - what C functions take - with no stored length or capacity. So
every `s += x` measures `s` (`strlen`), allocates a block for the whole result, copies both parts and frees the
old block: appending one character to a string of n costs O(n), and building a string piece by piece in a loop
is quadratic. The default library's `json.ts` builds a 100000-character string one `"["` at a time: 171 ms
natively, 6.6 s on wasm64 under the JavaScript test host before its allocator fixes (1.3 s after; PR #1185).
The game port and programs that build text, JSON, HTML or logs in loops hit the same wall.

The aim: an append to a local string costs time in proportion to what is appended (amortized), in every
memory model (none, rc, own, gc), on every target (native, wasm32/wasm64, Emscripten), JIT and exe, with no
change to what a string is anywhere else.

## Goals

- `s += x` and `s = s + x` (also `s = s + a + b ...`, and a template literal whose first part is `s`) on a
  local `string` variable: amortized O(len(x)) per append once the builder owns the buffer.
- Every memory model and target, without ownership proofs: correctness comes from the builder never
  writing into a buffer anything else may hold (see "Escape resets").
- `s` is an ordinary NUL-terminated string after every append: any read, C call or debugger sees the
  same text as today.

## Non-goals

- `.length`, comparison or hashing without `strlen` elsewhere (that is approach A below, a later design).
- Appends to fields (`this.text += x`), globals, captured variables, array elements, or a string built across
  functions (a builder passed around).
- Any change to the heap block header, the string layout or the C boundary. Objects and the default library
  built by an older compiler link unchanged.

## Anti-goals (a failure even if it is faster)

- Another holder of the string sees it change: a value taken before an append must keep its text.
- A leak or double free in any model, or a new report from the ownership verifier.
- Memory that stays doubled for long-lived strings built in a loop and kept (see "Spare capacity").

## Approaches considered (the user picked B)

- **A. Every heap string carries its length and capacity** in front of its header word. Broadest win (`.length`,
  hashing, compares), but changes the cross-module layout (everything rebuilt together), needs every `char*`
  from C copied on arrival (the game's `declare function ...: string`), and still needs proofs under none/gc.
  Left for a later design; B's builder stays useful under it.
- **B. A compiler-made builder for a local's appends** (this design). No layout or ABI change; all models.
  Does not help `.length` elsewhere or strings built across functions.
- **C. The allocator's usable size as capacity** (`mi_usable_size`), appending in place when the string has
  one holder. Still a `strlen` per append, and "one holder" is unknowable under none/gc. Dropped.

## How it works today (2026-12-10, main 7ceec0b05)

`s += "["` in a loop, after MLIRGen (the same under own and rc at this stage):

```
%9  = ts.Load(%4)                         // %4 = ts.Variable of s, not captured
%12 = ts.ArithmeticBinary(%9, %11) <+>    // {__owned_result, __owned_result_consumed}
ts.Retain(%12)
ts.ReleaseSlot(%4)
ts.Store(%12, %4)
```

`ArithmeticBinary` on strings becomes `ts.StringConcat` (LowerToLLVM.cpp, the binary lowering), lowered in
`StringConcatOpLowering`: a `strlen` per operand, one `MemoryAlloc`, copies, a terminator. `Retain` and
`ReleaseSlot` are what each model makes of them at lowering (rc counts, own's word, nothing under none/gc);
under own, ownership inference may already have erased the pair. Arrays already grow in place through
`LLVMCodeHelperBase::MemoryRealloc` (ArrayLayout.h), which keeps the block header across the move in every
model - the builder uses the same path.

Pass order (transform.cpp): MLIRGen, canonicalize, LowerToAffine (TS func, func, module), ownership
verifier (rc), ownership signature/facts/inference (own), ..., LowerToLLVM.

## Design

### The pass

A new function pass, `StringAppendBuilderPass`, on `ts.FuncOp` and `func.FuncOp` (async continuations),
placed after ownership inference and before LowerToLLVM: the verifier and inference see today's ops, and
the pass sees their settled result.

For each `ts.Variable` of type `!ts.string` with `captured = false` in the function, the pass finds its
**append sites**: a `ts.Store(%r, slot)` where `%r` is a string `ArithmeticBinary` `+` or a `ts.StringConcat`
whose first operand is a `ts.Load(slot)` with no other use, together with the `Retain(%r)` / `ReleaseSlot(slot)`
around it if present. A variable with no append site is left alone. A variable with one is given two hidden
`index` variables, `len` and `cap`, initialized to 0 next to the variable, and each append site becomes:

```
ts.StringAppend(slot, lenSlot, capSlot, %x1, %x2, ...)    // new op; the old Load/+/Retain/ReleaseSlot/Store go
```

(The operation names are a proposal; the builder may name them.)

### `ts.StringAppend` semantics (its lowering, in LowerToLLVM)

Let `p = *slot`, `n = *len`, `c = *cap`, and `k = sum(strlen(xi))` (a literal's length is a constant).

- **c == 0** - the buffer is not the builder's: `n = strlen(p)`, a null `p` taken as the text "null" exactly as
  `StringConcatOpLowering` takes it today (`nullStringAsText`: `null + "x"` is `"nullx"`), allocate `max(16, 2 * (n + k + 1))`
  bytes with `MemoryAlloc`, copy `p` then each `xi`, terminate, then **release the old value** exactly as
  `ReleaseSlot` would have (rc decrement, own's release, nothing under none/gc), store the new pointer,
  `n += k`, `c = size`.
- **c != 0, n + k + 1 <= c** - append in place: copy each `xi` at `p + n`, terminate, `n += k`. No allocation,
  no release.
- **c != 0, does not fit** - `MemoryRealloc(p, max(2 * c, n + k + 1))`, store the new pointer, append as
  above, `c = new size`. The block is the builder's, so no other holder sees the move.

An operand that is `p` itself (`s += s`), or points into it, is measured before any reallocation and copied
from the buffer's new address; `memmove`, not `memcpy`, where source and destination can overlap.

### Escape resets

The builder writes only into a buffer it allocated, and only while nothing else can hold it. Every use of the
variable that is not one of these **safe uses**:

- the `Load` feeding an append site's first operand,
- a `Load` whose result goes only to `ts.StringLength`, `ts.StringCompare`, a string comparison
  `LogicalBinary`, or is converted for printing in place (the builder lists the exact ops it accepts),
- the hidden `len`/`cap` accesses,

is preceded by `cap = 0` (a store of 0 just before the use, on its block - before, not after, so a use that
throws, a call inside a `try`, cannot leave `cap` set on the way to a catch that appends). That covers a `Load` given to a call,
stored into a field, array or another variable, captured, returned, yielded or thrown, and any other `Store`
to the variable (`s = "x"`): after it, the next append copies into a fresh buffer and whoever took the old
value keeps it unchanged. Because a reset precedes every unsafe use on every path, the invariant "if `cap != 0`,
the buffer was allocated by this builder and has not been seen by anything else since" holds at every append.

Under rc and own the reset is also what keeps counts right: the only reference that is ever skipped is the
slot's own, to a buffer nobody else has.

### Spare capacity

A string built by the builder has up to twice its length allocated. At the reset points, before the use, a buffer whose spare room is more than half of it and more than 4 KB is first shrunk with
`MemoryRealloc` to its exact size (the builder's call, not the user's; the threshold may be tuned). Short
strings, the common case in a game's per-frame text, are never shrunk.

### Memory models and targets

- **none, gc**: no releases to emit; `MemoryAlloc`/`MemoryRealloc` already map to the model's allocator
  (`GC_malloc`/`GC_realloc` through the existing mapping).
- **rc**: the c == 0 path releases the old value with rc's release; a fresh buffer's count word is 0 (one
  owner, the slot).
- **own**: same through own's release; the `__owned_result` facts on the replaced ops need no counterpart (the
  op is not visible to inference, which has already run).
- **wasm**: `MemoryRealloc` is `ts_realloc` there (host.mjs or Emscripten's libc); no bulk-memory ops beyond
  what `replaceWasmBulkMemory` already handles.
- **async**: `s` stays a `ts.Variable` of the function (only the awaited expression is outlined into
\1
  *As built:* an `await` whose expression reads `s` (`await g(s)`) hands the variable's storage to the
  outlined function, which turns the builder off for `s` in that function; `s += await h()` reads `s` before
  the suspension and adds after it, which is not one site. Both copy as before - correct, not faster.
  Carrying the builder into the continuation is a design of its own.
- **generators**: a generator's locals are fields of the generator object (`PropertyRef` into its tuple), which
  this design leaves alone (fields are a non-goal): appends there stay as today, correct and not faster.
  (Settled while writing this up, not asked of the user.)

## Testing

- Correctness corpus (all four models, JIT and exe, wasm legs): appends in loops and straight-line code;
  `s = s + a + b` and template literals; `s += s`; an alias taken mid-loop (`t = s; s += "x"` - `t` unchanged);
  `s` passed to a function, pushed to an array, captured by a closure, returned, thrown; reassignment
  (`s = "a"`) between appends; null/undefined `s` (`"nullx"`, as today); appends inside try/catch with a
  throwing call between them; async functions (sped up); generators (unchanged, still correct).
- The ownership verifier and own's leak checks stay silent; the mm fuzzer (tslang/test/fuzz/mm_fuzz.py)
  with string appends added.
- Performance: a test that appends 1,000,000 characters must finish well inside its timeout (quadratic
  takes minutes), natively and on wasm; json.ts's loop drops from 171 ms to a few ms natively.

## Left to the builder

- Exact op names, where the hidden variables are declared, and the list of safe uses.
- Whether the c == 0 copy reuses `StringConcatOpLowering`'s code.
- The shrink threshold, and the growth factor (2 proposed).
- Whether `rc` may also skip the reset when a runtime count check shows one holder (a later refinement).
