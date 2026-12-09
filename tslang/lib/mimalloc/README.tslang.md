# mimalloc (vendored)

[mimalloc](https://github.com/microsoft/mimalloc) **v2.2.4** (commit `fbd8b99c2b828428947d70fdc046bb55609be93e`),
MIT licensed (see `LICENSE`). Only `include/` and `src/` are kept; the ETW manifest files under
`src/prim/windows/` and everything else of the upstream tree are left out.

Built as one translation unit (`src/static.c`) into `TypeScriptMimalloc` (see
`lib/TypeScriptMimalloc`) - the heap a Windows executable built by tslang allocates from - and into
tslang.exe, whose JIT gives it to the program it runs.

To update: replace `include/` and `src/` with the new release's, drop the ETW files again, put
back the local change below, and update the version above.

Local change: `src/alloc-override.c`, with `TSLANG_LARGE_BLOCKS` defined (the Linux
`TypeScriptMimalloc`), forwards `malloc`, `calloc` and `realloc` to
`include/TypeScript/MimallocLargeBlocks.h`, which places each large block apart from the one before
in a 4 KiB page (GitHub #1153).
