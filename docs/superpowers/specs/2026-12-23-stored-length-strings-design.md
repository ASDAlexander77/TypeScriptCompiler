# Strings with a stored length (#2424)

Approved 2026-12-23. The split between the two kinds is the user's: `string` is text with its length,
`Ref<char>` is a C string.

## Why

`s.length` is a `strlen`. #2425 finds it once per loop, but a parser that reads one character per call
still walks the whole text at every call: 300 KB takes 0.7-3.8 s, Node about 1 ms.

## The two kinds

| Type | What it is | Length | Ends with a zero byte |
|---|---|---|---|
| `string` | the program's own text | stored in front of it | yes |
| `Ref<char>` | a pointer to characters: C's text, or a buffer | found by looking for the zero | as C left it |

Conversions:

| From -> to | What happens |
|---|---|
| `string` -> `Ref<char>` (a parameter, a cast) | the same pointer, nothing copied |
| `Ref<char>`, `Reference<char>`, `Opaque` -> `string` | null stays null; else the length is found and the text copied |
| pointer cast to `string` directly as an argument of a `declare`d C function | the pointer itself, nothing copied |
| result of a `declare`d C function that returns `string` | copied, as today (`00c_string_copy.ts`) |

## Layout

    base                 base+4                payload = base+8
    [length, 32 bits]    [count, 32 bits]      characters ... 0

- The count word stays right in front of the payload, so retain, release, share, `any`, WeakRef and
  descriptors read a string's block as they read every other one.
- Every heap block has the same header of 8 bytes, on every target (USER RULING 2026-12-23: 32 bits
  are enough for both, "Pack them first"). In a block that is no string the length half is unused, so
  a string is allocated, reallocated and freed as any block is. The first version had two words of 64
  bits in front of a string: a million short strings under `-mm=none` took half as much memory again.
- The count is 32 bits in every block, as code that frees a block often does not know what is in it.
  Under own its two halves (extra owners, WeakRefs) go to 32,767 each; past that the block is never
  freed (Defines.h, `HEAP_BLOCK_IMMORTAL`). It was so on 32-bit targets before.
- gc accepts a pointer into a block (`ALL_INTERIOR_POINTERS`).
- A literal is a static block of the same shape: length, immortal count, characters.
- A text is shorter than 4 GB.

## Rules

1. Every place that makes a string stores its length before the pointer is seen by anything else.
2. `resize(n)` stores n (never more than what the block holds). A writer that fills less resizes again.
3. A string's length stops at its first zero byte, as today (#1898): literals and conversions that
   could hold one store the length up to it.
4. Text that C writes goes through `Ref<char>`. C that shortens a `string` it was given would leave
   the stored length wrong.
5. A function C calls (an export for a C host, a callback given to C) takes `Ref<char>`; a `string`
   parameter there would have no length in front of it.

## Code that breaks, and what helps

- `const s = <string><Opaque>Ref(buffer[0]); strcpy(s, v);` used `s` as a window onto the buffer. `s` is
  now a copy, so the write is lost. The compiler warns when a string made from a pointer is given
  to a C function, and names `Ref<char>` as the type to use.
- Programs and libraries must be built with the same compiler version, as the block layout changes.

## Order of work

1. Helpers: `StringAlloc`, `StringLength`, `StringSetLength`,
   `StringFromC` in `LLVMCodeHelperBase`; the literal's block.
2. Every maker, then the readers (`length`, concatenation, comparison), then the free paths.
3. Casts from pointers; the warning.
4. The library: buffers and C declarations move to `Ref<char>`. alpha165 compiles that form too, so
   this lands first and the library's CI keeps working.
5. `StringLengthPass` (#2425): a length load needs no hoisting of a `strlen`; remove what is not needed.

## Checks

- A debug option `--check-string-length` compares the stored length with `strlen` at each read and
  stops the program when they differ. The whole suite runs with it once per memory model.
- Linux heap (WSL) for rc and own, wasm32, wasm64 and Emscripten, JIT and exe, a shared library.
- `lex.ts` at 100 and 300 KB grows linearly; the 44 kernels are not slower.
