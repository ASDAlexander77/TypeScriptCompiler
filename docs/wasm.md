# WebAssembly

tslang targets `wasm32-unknown-unknown` and `wasm64-unknown-unknown`. The current way to run a
program is the JavaScript host in [tslang/test/wasm](../tslang/test/wasm/README.md) (`host.mjs`,
`run.mjs`), which provides the C library imports, exceptions, async and threads, for Node and the
browser:

```bat
tslang --emit=exe -mm=rc --opt -mtriple=wasm32-unknown-unknown --default-lib-path=<...>\__build -o=hello.wasm hello.ts
node run.mjs hello.wasm
```

`-mm=gc` is not available for wasm: pass `-mm=rc`, `-mm=own` or `-mm=none`. The default library for
wasm is built by `scripts\build_wasm.bat` / `scripts/build_wasm.sh` in the
[Default Library repo](https://github.com/ASDAlexander77/TypeScriptCompilerDefaultLib/).

Every wasm object has, besides LLVM's default features, `exception-handling` (`try`/`catch`),
`tail-call` (a call right before its function's return is a `return_call`), and `atomics` and
`bulk-memory` (threads). They are in every current browser and in Node 20 and later.
`-mattr=-tail-call` leaves tail calls out. Exceptions are in the legacy encoding (`try`/`catch`
instructions, LLVM's default), not Wasm 3.0's `exnref`.

## Emscripten

An object for `wasm32-pc-emscripten` links with C code under Emscripten. Its `try`/`catch` is wasm
exception handling, decided by Emscripten's C++ runtime (libc++abi), so link it with `em++` - which
brings that runtime - and `-fwasm-exceptions`.

The default library has a build for Emscripten (the default library's `scripts\build_emscripten.bat`
/ `scripts/build_emscripten.sh`). Unlike the `wasm32-unknown-unknown` one, it is the whole library:
its C++ wrappers (strings, `RegExp` on `std::regex`, dates, `process`) are built with `em++ -pthread`,
and it holds an async runtime whose tasks run on the thread that started them. Link the program with
it and nothing else, no JavaScript host and no C stand-ins:

```bat
tslang --emit=obj --entry-point -mm=none -mtriple=wasm32-pc-emscripten --default-lib-path=<...>\__build -o game.o game.ts
em++ game.o <...>\__build\defaultlib\lib\wasm32\pc\emscripten\unknown\release\none\libTypeScriptDefaultLib.a -fwasm-exceptions -o game.js
node game.js
```

tslang can also link a standalone WASI program itself, with Emscripten's sysroot (dlmalloc, the
standalone-wasm C library with memory growth, libc++, the builtins, and the wasm-exceptions
libc++abi/libunwind) and the default library:

```bat
tslang --emit=exe -mm=none -mtriple=wasm32-pc-emscripten --emsdk-sysroot-path=<emsdk>/upstream/emscripten/cache/sysroot --default-lib-path=<...>\__build -o game.wasm game.ts
node tslang\test\wasm\run_wasi.mjs game.wasm
```

It imports only `wasi_snapshot_preview1`, so any WASI runtime runs it (node's `wasi` module, wasmtime).
`node tslang\test\wasm\run_tests.mjs --triple=emscripten` runs the test corpus this way.

### Threads

A program linked with `em++ -pthread` has threads: `Thread.spawn`, `Worker` and `Atomics.wait` run on
Emscripten's pthreads, each a Web Worker (a `worker_threads` worker under Node) on the program's
shared memory. tslang's objects for this target always have the `atomics` and `bulk-memory` features
a shared memory needs, and the default library is built with `-pthread`, so the same objects and
archive link with or without it.

```bat
em++ game.o <...>\libTypeScriptDefaultLib.a -pthread -fwasm-exceptions -sPROXY_TO_PTHREAD -sEXIT_RUNTIME=1 -sALLOW_MEMORY_GROWTH -o game.js
node game.js
```

- `-sPROXY_TO_PTHREAD` runs `main` on a thread of its own. A browser's main thread cannot block, and
  Emscripten starts a new thread's worker from it, so a `main` that joins a thread or waits in
  `Atomics.wait` on the main thread itself never sees the thread start. (Or start the workers ahead of
  time with `-sPTHREAD_POOL_SIZE=<n>`, at least as many as run at once.)
- `-sEXIT_RUNTIME=1` ends the program, with `main`'s exit code, when `main` returns.
- In a browser, a shared memory needs a cross-origin isolated page: serve it with
  `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.
- `async` stays on its thread: an async function called on a thread runs its tasks on that thread,
  and an `await` waits for them there.

A program linked without `-pthread`, or by `tslang --emit=exe` (a standalone program has no
JavaScript to start a worker with), has one thread: `Thread.spawn` and `new Worker` throw there.
`node tslang\test\wasm\run_tests.mjs --triple=emscripten-pthread` compiles the test corpus to objects,
links each with `em++ -pthread` (and `-sNODERAWFS=1`: Node's file system) and runs it under Node.

What differs from the native targets:

- **Threads only with `em++ -pthread`** (see above). `async` and `await` work either way: an `await`
  runs the queued tasks until what it waits for is ready.
- **No file system in a standalone program.** Emscripten's standalone C library has stdio only, so
  `fs` calls fail. Under `em++` the program has Emscripten's file system, but the default library's
  `fs` and `process` tests do not pass there yet, with or without `-pthread` (`-sNODERAWFS=1`: an
  exception escapes `fs.ts`; `process.ts` stops on an assertion that `argv` has the program's name).
- **No network.** `fetch` fails.
- **An `Error`'s `stack` has no frames.** A wasm program cannot walk its own call stack.
- **`--no-default-lib` has no async runtime.** It lives in the default library for this target, so
  such a program cannot use `async`.

## Minimal loader without the default library (older recipe)

Build

```bat
tslang.exe --emit=exe -mm=none -mtriple=wasm32-unknown-unknown hello.ts
```

Run ``run.html``

<details>
<summary>Click to expand the full <code>run.html</code> WebAssembly loader</summary>

```html
<!DOCTYPE html>
<html>

<head></head>

<body>
    <script type="module">
        let buffer;
        let buffer32;
        let buffer64;
        let bufferF64;
        let heap;

        let heap_base, heap_end, stack_low, stack_high;

        const allocated = [];

        const allocatedSize = (addr) => {
            return allocated["" + addr];
        };

        const setAllocatedSize = (addr, newSize) => {
            allocated["" + addr] = newSize;
        };

        const expand = (addr, newSize) => {

            const aligned_newSize = newSize + (4 - (newSize % 4))

            const end = addr + allocatedSize(addr);
            const newEnd = addr + aligned_newSize;

            for (const allocatedAddr in allocated) {
                const beginAllocatedAddr = parseInt(allocatedAddr);
                const endAllocatedAddr = beginAllocatedAddr + allocated[allocatedAddr];
                if (beginAllocatedAddr != addr && addr < endAllocatedAddr && newEnd > beginAllocatedAddr) {
                    return false;
                }
            }

            setAllocatedSize(addr, aligned_newSize);
            if (addr + aligned_newSize > heap) heap = addr + aligned_newSize;
            return true;
        };

        const endOf = (addr) => { while (buffer[addr] != 0) { addr++; if (addr > heap_end) throw "out of memory boundary"; }; return addr; };
        const strOf = (addr) => String.fromCharCode(...buffer.slice(addr, endOf(addr)));
        const copyStr = (dst, src) => { while (buffer[src] != 0) buffer[dst++] = buffer[src++]; buffer[dst] = 0; return dst; };
        const ncopy = (dst, src, count) => { while (count-- > 0) buffer[dst++] = buffer[src++]; return dst; };
        const append = (dst, src) => copyStr(endOf(dst), src);
        const cmp = (addrL, addrR) => { while (buffer[addrL] != 0) { if (buffer[addrL] != buffer[addrR]) break; addrL++; addrR++; } return buffer[addrL] - buffer[addrR]; };
        const prn = (str, addr) => { for (let i = 0; i < str.length; i++) buffer[addr++] = str.charCodeAt(i); buffer[addr] = 0; return addr; };
        const clear = (addr, size, val) => { for (let i = 0; i < size; i++) buffer[addr++] = val; };
        const aligned_alloc = (size) => { 
            const aligned_size = size + (4 - (size % 4)); 
            if ((heap + aligned_size) > heap_end) throw "out of memory"; 
            setAllocatedSize(heap, aligned_size); 
            const heapCurrent = heap; 
            heap += aligned_size; 
            return heapCurrent; 
        };
        const free = (addr) => delete allocated["" + addr];
        const realloc = (addr, size) => {
            if (!expand(addr, size)) {
                const newAddr = aligned_alloc(size);
                ncopy(newAddr, addr, allocatedSize(addr));
                free(addr);
                return newAddr;
            }

            return addr;
        }

        const envObj = {
            memory: new WebAssembly.Memory({ initial: 256 }),
            table: new WebAssembly.Table({
                initial: 0,
                element: 'anyfunc',
            }),
            fmod: (arg1, arg2) => arg1 % arg2,
            sqrt: (arg1) => Math.sqrt(arg1),
            floor: (arg1) => Math.floor(arg1),
            pow: (arg1, arg2) => Math.pow(arg1, arg2),
            fabs: (arg1) => Math.abs(arg1),
            _assert: (msg, file, line) => console.assert(false, strOf(msg), "| file:", strOf(file), "| line:", line, " DBG:", path),
            puts: (arg) => output += strOf(arg) + '\n',
            strcpy: copyStr,
            strcat: append,
            strcmp: cmp,
            strlen: (addr) => endOf(addr) - addr,
            malloc: aligned_alloc,
            realloc: realloc,
            free: free,
            memset: (addr, size, val) => clear(addr, size, val),
            atoi: (addr, rdx) => parseInt(strOf(addr), rdx),
            atof: (addr) => parseFloat(strOf(addr)),
            sprintf_s: (addr, sizeOfBuffer, format, ...args) => {
                const formatStr = strOf(format);
                switch (formatStr) {
                    case "%d": prn(buffer32[args[0] >> 2].toString(), addr); break;
                    case "%g": prn(bufferF64[args[0] >> 3].toString(), addr); break;
                    case "%llu": prn(buffer64[args[0] >> 3].toString(), addr); break;
                    default: throw "not implemented"; 
                }

                return 0;
            },
        }

        const config = {
            env: envObj,
        };

        WebAssembly.instantiateStreaming(fetch("./hello.wasm"), config)
            .then(results => {
                const { main, __wasm_call_ctors, __heap_base, __heap_end, __stack_low, __stack_high } = results.instance.exports;
                buffer = new Uint8Array(results.instance.exports.memory.buffer);
                buffer32 = new Uint32Array(results.instance.exports.memory.buffer);
                buffer64 = new BigUint64Array(results.instance.exports.memory.buffer);
                bufferF64 = new Float64Array(results.instance.exports.memory.buffer);
                heap = heap_base = __heap_base, heap_end = __heap_end, stack_low = __stack_low, stack_high = __stack_high;
                try
                {
                    if (__wasm_call_ctors) __wasm_call_ctors();
                    main();
                }
                catch (e)
                {
                    console.error(e);
                }
            });
    </script>
</body>

</html>
```

</details>
