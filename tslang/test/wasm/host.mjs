// The host of a tslang wasm program (wasm32-unknown-unknown or wasm64-unknown-unknown).
//
// These targets have no C library. tslang links a wasm program with --allow-undefined, so what the C
// library and the default library's C++ wrappers provide on other targets (malloc, snprintf, puts,
// regexp_*, stdio_write, the time functions, ...) are imports from the `env` module, implemented
// here in JavaScript. One module for Node (run.mjs) and the browser (index.html): Node-only parts
// (stdin, fs, process) are used only when `node` is passed in.
//
// Pointers and size_t are i32 on wasm32 and i64 on wasm64, which JavaScript sees as a Number and a
// BigInt. Every import takes them through N() and returns them through P(); C's `long long` (time_t,
// tslang's `long`) is an i64 on both and so always a BigInt.
//
//   const host = createHost({ args, write, node });
//   const instance = await host.instantiate(bytes);
//   const exitCode = host.run(instance);

export class ExitSignal extends Error
{
    constructor(code)
    {
        super(`exit(${code})`);
        this.code = code;
    }
}

// a C++ exception nothing caught: run() turns the WebAssembly.Exception that left main into this
export class UncaughtThrow extends Error
{
    constructor(objectAddress)
    {
        super("uncaught exception");
        this.objectAddress = objectAddress;
    }
}

// A module's memory: { is64, imported, shared, initial, maximum } (pages), from the limits of its
// memory section or, for a program that starts threads, of its `env.memory` import (a shared memory
// the host makes, and passes to each thread's worker). The C++ exception tag the module imports
// carries a pointer, an i64 in a memory64 (wasm64) module.
// Writes all of text to fd with Node's fs. A pipe Node made non-blocking (stdout under a parent
// that reads it, as run_tests.mjs and CI do) takes part of a write, or none (EAGAIN) while it is
// full: write the rest once it drains, as a C library's blocking write would.
export function writeAllSync(fs, fd, text)
{
    const bytes = typeof text === "string" ? new TextEncoder().encode(text) : text;
    let wait;
    for (let off = 0; off < bytes.length;)
    {
        try
        {
            off += fs.writeSync(fd, bytes, off, bytes.length - off);
        }
        catch (e)
        {
            if (e?.code !== "EAGAIN") throw e;
            Atomics.wait(wait ??= new Int32Array(new SharedArrayBuffer(4)), 0, 0, 1);
        }
    }
}

// A program's output under Node, buffered as a C library buffers stdout into a pipe: a program
// that prints a line at a time (00stack_test prints two million) would otherwise make a write
// call per line, too slow on a busy CI runner. stdout is written out at 64 KB, before anything
// goes to stderr, by flush() (the host calls it before it blocks or reads stdin) and at the end.
// write() takes text, writeBytes() the program's bytes as they are (binary output: a length
// prefix, a byte of 0x80 and up that is not UTF-8).
export function bufferedOutput(fs)
{
    let pending = [], size = 0;
    const encoder = new TextEncoder();
    const flush = () =>
    {
        if (size === 0) return;
        const chunks = pending.map((c) => (typeof c === "string" ? encoder.encode(c) : c));
        pending = [];
        size = 0;
        const all = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
        let off = 0;
        for (const c of chunks) { all.set(c, off); off += c.length; }
        writeAllSync(fs, 1, all);
    };
    const write = (fd, data) =>
    {
        if (fd === 2)
        {
            flush();
            writeAllSync(fs, 2, data);
            return;
        }

        pending.push(data);
        size += data.length;
        if (size >= 65536) flush();
    };
    return { write, writeBytes: write, flush };
}

export function memoryOf(bytes)
{
    const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0, bytes.byteLength);
    let p = 8;
    const leb = () => { let r = 0, scale = 1, c; do { c = b[p++]; r += (c & 0x7f) * scale; scale *= 128; } while (c & 0x80); return r; };
    const skipName = () => { const n = leb(); p += n; };
    const limits = (imported) =>
    {
        const flags = b[p++];
        const initial = leb();
        const maximum = flags & 0x01 ? leb() : undefined;
        return { is64: (flags & 0x04) !== 0, shared: (flags & 0x02) !== 0, imported, initial, maximum };
    };
    while (p < b.length)
    {
        const id = b[p++];
        const size = leb();
        const end = p + size;
        if (id === 2)
        {
            for (let count = leb(); count > 0; count--)
            {
                skipName();
                skipName();
                const kind = b[p++];
                if (kind === 2) return limits(true);
                if (kind === 0) leb();                      // a function: its type
                else if (kind === 1) { p++; limits(false); } // a table: its element type, limits
                else if (kind === 3) p += 2;                // a global: its type, mutability
                else if (kind === 4) { p++; leb(); }        // a tag: its attribute, type
            }
        }
        if (id === 5 && leb() > 0) return limits(false);
        p = end;
    }

    return { is64: false, shared: false, imported: false, initial: 0, maximum: undefined };
}

export function isMemory64(bytes)
{
    return memoryOf(bytes).is64;
}

const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

// One half-precision slot and its bits, for the f16 conversions (__truncdfhf2 and the rest)
const halfSlot = typeof Float16Array === "function" ? new Float16Array(1) : null;
const halfSlotBits = halfSlot ? new Uint16Array(halfSlot.buffer) : null;
const needHalf = () => {
    if (!halfSlot) throw new Error("this JavaScript engine has no Float16Array, which the f16 conversions need (Node 24 or later)");
};
const halfBits = (x) => { needHalf(); halfSlot[0] = x; return halfSlotBits[0]; };
const halfValue = (h) => { needHalf(); halfSlotBits[0] = h & 0xffff; return halfSlot[0]; };

// C's fmax (max) and fmin: the number when the other is a NaN, and -0 below +0
const cMinMax = (x, y, max) => {
    if (Number.isNaN(x)) return y;
    if (Number.isNaN(y)) return x;
    return max ? Math.max(x, y) : Math.min(x, y);
};

// SHA-256 kept in 108 bytes: the 8 words of the hash, how many bytes it has had (a double), how many of them wait in
// the block, and the block
const sha256 = (() =>
{
    const K = new Uint32Array([
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);
    const INITIAL = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    const LENGTH = 32, USED = 40, BLOCK = 44;
    const viewOf = (s) => new DataView(s.buffer, s.byteOffset, s.byteLength);
    const rotate = (x, n) => (x >>> n) | (x << (32 - n));
    const w = new Uint32Array(64);

    const compress = (view) =>
    {
        for (let i = 0; i < 16; i++) w[i] = view.getUint32(BLOCK + i * 4);
        for (let i = 16; i < 64; i++)
        {
            const x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (rotate(x, 7) ^ rotate(x, 18) ^ (x >>> 3)) + w[i - 7] + (rotate(y, 17) ^ rotate(y, 19) ^ (y >>> 10));
        }

        const h = INITIAL.map((_, i) => view.getUint32(i * 4));
        let [a, b, c, d, e, f, g, k] = h;
        for (let i = 0; i < 64; i++)
        {
            const t1 = (k + (rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
            const t2 = ((rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
            [k, g, f, e, d, c, b, a] = [g, f, e, (d + t1) | 0, c, b, a, (t1 + t2) | 0];
        }

        [a, b, c, d, e, f, g, k].forEach((v, i) => view.setUint32(i * 4, h[i] + v));
        view.setUint32(USED, 0);
    };

    const start = (s) =>
    {
        s.fill(0);
        INITIAL.forEach((v, i) => viewOf(s).setUint32(i * 4, v));
    };

    const add = (s, data) =>
    {
        const view = viewOf(s);
        view.setFloat64(LENGTH, view.getFloat64(LENGTH) + data.length);
        for (let at = 0; at < data.length;)
        {
            const used = view.getUint32(USED);
            const taken = Math.min(64 - used, data.length - at);
            s.set(data.subarray(at, at + taken), BLOCK + used);
            view.setUint32(USED, used + taken);
            at += taken;
            if (used + taken === 64) compress(view);
        }
    };

    // the 32 bytes
    const finish = (s) =>
    {
        const view = viewOf(s);
        const length = view.getFloat64(LENGTH);
        const used = view.getUint32(USED);
        s[BLOCK + used] = 0x80;
        s.fill(0, BLOCK + used + 1, BLOCK + 64);
        if (used >= 56)
        {
            compress(view);
            s.fill(0, BLOCK, BLOCK + 64);
        }

        view.setBigUint64(BLOCK + 56, BigInt(length) * 8n);
        compress(view);
        return s.slice(0, 32);
    };

    return { start, add, finish };
})();

export function createHost(options = {})
{
    const args = options.args ?? ["program.wasm"];
    const write = options.write ?? ((fd, text) => (fd === 2 ? console.error : console.log)(text));
    // writes out what write() holds back: before the thread blocks or reads stdin
    const flush = options.flush ?? (() => { });
    const node = options.node; // { fs, process } under Node

    let instance;
    let memory;
    let is64 = false;
    // a program that starts threads: its memory is shared, and its compiled module goes to each
    // thread's worker
    let sharedMemory = false;
    let compiledModule;

    // C++ exceptions (see __cxa_throw): the module's tag, made by instantiate(); each thrown object's
    // type_info and handler count; the exceptions being handled, innermost last
    let cppExceptionTag;
    const exceptions = new Map();
    const handled = [];

    const N = (v) => Number(v);
    const P = (v) => (is64 ? BigInt(v) : v);

    // The memory's bytes, up to date. When another thread has grown a shared memory, this thread's
    // memory.buffer lags until its isolate handles the grow (the wasm code sees the new size at
    // once, JavaScript does not), and a block another thread just allocated can lie past its end:
    // memory.grow(0) brings it up to date. Every address a program holds is below the heap's top
    // (its stacks and thread blocks are heap blocks too), so a view that ends before the top is stale.
    const buffer = () =>
    {
        let b = memory.buffer;
        if (sharedMemory && heap && new DataView(b).getFloat64(heap + 8, true) > b.byteLength)
        {
            memory.grow(is64 ? 0n : 0);
            b = memory.buffer;
        }
        return b;
    };
    const u8 = () => new Uint8Array(buffer());
    const dv = () => new DataView(buffer());

    const utf8Decoder = new TextDecoder("utf-8");
    // the program's bytes, unchanged where the writer takes bytes (Node); as text where it takes text
    const writeBytes = options.writeBytes ?? ((fd, bytes) => write(fd, utf8Decoder.decode(bytes)));
    const utf8Encoder = new TextEncoder();

    // the typed array's own search for the 0, not a loop in JavaScript (strlen, on every concatenation)
    const cstrEnd = (p) => { const m = u8(); const end = m.indexOf(0, p); return end < 0 ? m.length : end; };
    const bytesOf = (p, n) => u8().slice(p, p + n);
    // a browser's TextDecoder takes no view of a SharedArrayBuffer: a copy of the bytes then
    const readStr = (p) => { p = N(p); if (p === 0) return ""; const view = u8().subarray(p, cstrEnd(p)); return utf8Decoder.decode(sharedMemory ? view.slice() : view); };
    // one char per byte: the regex wrappers count positions in bytes, as std::cmatch does over a char*
    const readLatin1 = (p) => { p = N(p); let s = ""; const m = u8(); for (let e = cstrEnd(p); p < e; p++) s += String.fromCharCode(m[p]); return s; };
    const latin1Bytes = (s) => { const b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i) & 0xff; return b; };
    // `bytes` and a 0 at `p`, at most `max` bytes with the 0
    const writeBytesZ = (p, bytes, max = Infinity) =>
    {
        p = N(p);
        if (max <= 0) return 0;
        const n = Math.min(bytes.length, max - 1);
        u8().set(bytes.subarray(0, n), p);
        u8()[p + n] = 0;
        return n;
    };
    const writeStrZ = (p, s, max) => writeBytesZ(p, utf8Encoder.encode(s), max);

    // ---- the heap: free lists per 16-byte size class above a bump pointer, the memory grown as needed ----
    //
    // All of it lives in the module's memory, from __heap_base on, so that the threads, each a worker
    // with a host of its own, share it: one thread frees what another allocated. A lock (an Atomics
    // compare-exchange, which works on an unshared memory too) guards it. At `heap`:
    //   +0 the lock (i32); +8 the top (f64); +16 the free lists of blocks of 16, 32, ... SMALL bytes,
    //   then of larger blocks (f64 heads).
    // A block has a 16-byte header: MAGIC (u32) while it is given out, its size in 16-byte units (u32),
    // and, while it is free, the next free block (f64). A free block's own bytes are left as they were,
    // as a C heap's mostly are.

    const ALIGN = 16;
    const SMALL = 4096;
    const MAGIC = 0x7a5f11ed;
    const HEADER = 16;
    let heap = 0;
    const topAt = () => heap + 8;
    const headAt = (size) => heap + 16 + 8 * (size <= SMALL ? size / ALIGN - 1 : SMALL / ALIGN);
    const HEAP_CONTROL = 16 + 8 * (SMALL / ALIGN + 1);

    const lockHeap = () =>
    {
        const i32 = new Int32Array(memory.buffer, heap, 1);
        for (let spins = 0; Atomics.compareExchange(i32, 0, 0, 1) !== 0; spins++)
        {
            if (spins > 100) try { Atomics.wait(i32, 0, 1, 1); } catch { }
        }
    };
    const unlockHeap = () => { const i32 = new Int32Array(memory.buffer, heap, 1); Atomics.store(i32, 0, 0); if (sharedMemory) Atomics.notify(i32, 0, 1); };
    const withHeap = (f) => { lockHeap(); try { return f(); } finally { unlockHeap(); } };

    const ensure = (end) =>
    {
        const have = buffer().byteLength;
        if (end <= have) return;
        // at least a quarter more each time: a heap that keeps growing (a string appended to a character at a
        // time, json.ts) grew a few pages per call, and memory.grow was most of the run; just what is needed
        // when that much is more than the memory's maximum
        const needed = Math.ceil((end - have) / 65536);
        const pages = Math.max(needed, Math.ceil(have / 65536 / 4));
        try { memory.grow(is64 ? BigInt(pages) : pages); }
        catch (e) { if (pages === needed) throw e; memory.grow(is64 ? BigInt(needed) : needed); }
    };

    // run() makes the heap of a program; a thread's host only finds it
    const findHeap = () => { heap = Math.ceil(Number(instance.exports.__heap_base.value) / ALIGN) * ALIGN; };
    const initHeap = () =>
    {
        findHeap();
        ensure(heap + HEAP_CONTROL);
        u8().fill(0, heap, heap + HEAP_CONTROL);
        dv().setFloat64(topAt(), heap + HEAP_CONTROL, true);
    };

    const blockSize = (p, what) =>
    {
        const d = dv();
        if (d.getUint32(p - HEADER, true) !== MAGIC) throw new Error(`${what} of ${p}: not a block the heap gave out`);
        return d.getUint32(p - HEADER + 4, true) * ALIGN;
    };

    const malloc = (size) => withHeap(() =>
    {
        size = Math.max(ALIGN, Math.ceil(N(size) / ALIGN) * ALIGN);
        const d = dv();
        let p = 0;
        if (size <= SMALL)
        {
            const head = headAt(size);
            p = d.getFloat64(head, true);
            if (p) d.setFloat64(head, d.getFloat64(p - 8, true), true);
        }
        else
        {
            // first fit, among the large blocks no more than twice the size, and among the first 64 of the list:
            // blocks that fit nothing (a string's every shorter version, appended to a character at a time) pile
            // up on it, and every allocation walked them all
            for (let link = headAt(size), q = d.getFloat64(link, true), seen = 0; q && seen < 64; link = q - 8, q = d.getFloat64(q - 8, true), seen++)
            {
                const has = d.getUint32(q - HEADER + 4, true) * ALIGN;
                if (has >= size && has <= 2 * size)
                {
                    d.setFloat64(link, d.getFloat64(q - 8, true), true);
                    p = q;
                    size = has;
                    break;
                }
            }
        }

        if (!p)
        {
            const top = d.getFloat64(topAt(), true);
            p = top + HEADER;
            ensure(p + size);
            dv().setFloat64(topAt(), p + size, true);
        }

        const e = dv();
        e.setUint32(p - HEADER, MAGIC, true);
        e.setUint32(p - HEADER + 4, size / ALIGN, true);
        return p;
    });

    const free = (p) =>
    {
        p = N(p);
        if (p === 0) return;
        withHeap(() =>
        {
            const size = blockSize(p, "free");
            const d = dv();
            d.setUint32(p - HEADER, 0, true);
            const head = headAt(size);
            d.setFloat64(p - 8, d.getFloat64(head, true), true);
            d.setFloat64(head, p, true);
        });
    };

    const realloc = (p, size) =>
    {
        p = N(p);
        size = N(size);
        if (p === 0) return malloc(size);
        const old = blockSize(p, "realloc");
        if (size <= old) return p;
        const q = malloc(size);
        u8().copyWithin(q, p, p + old);
        free(p);
        return q;
    };

    const calloc = (count, size) =>
    {
        const n = N(count) * N(size);
        const p = malloc(n);
        u8().fill(0, p, p + n);
        return p;
    };

    // a C function pointer is an index into the function table, which is a table64 - an i64 index,
    // a BigInt - in a wasm64 module
    const functionAt = (p) => instance.exports.__indirect_function_table.get(is64 ? BigInt(p) : N(p));

    // ---- threads (see tslang_thread_spawn, runThread) ----

    const THREAD_STACK = 1 << 20;
    // The stack grows down from its top, which the wasm ABI keeps on a 16-byte boundary: the code is
    // compiled knowing that (an address in a frame may be made with `or`), and `malloc` promises 8 only.
    // On a top that is 8 off, a thread read a number's text 8 bytes from where it had written it.
    const stackTopOf = stack => stack + THREAD_STACK - ((stack + THREAD_STACK) % 16);
    const THREAD_RETURNED = 0, THREAD_EXITED = 1, THREAD_FAILED = 2;
    let moduleMemoryType;
    // each started thread not yet joined: its worker, stack and thread-local storage, by control block
    const threads = new Map();

    // a blocking sleep: Atomics.wait where the thread may block (Node), else (a browser's main
    // thread) a busy wait
    const sleepFor = (millis) =>
    {
        flush();
        try { Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, millis); return; } catch { }
        const end = Date.now() + millis;
        while (Date.now() < end) { }
    };

    const atomicsWait = (ArrayType, address, expected, timeoutMs) =>
    {
        const timeout = Number.isNaN(timeoutMs) ? Infinity : Math.max(0, timeoutMs);
        const index = address / ArrayType.BYTES_PER_ELEMENT;
        if (sharedMemory)
        {
            flush();
            const result = Atomics.wait(new ArrayType(buffer()), index, expected, timeout);
            return result === "ok" ? 0 : result === "not-equal" ? 1 : 2;
        }

        if (new ArrayType(buffer())[index] !== expected) return 1;
        if (timeout === Infinity) throw new Error("Atomics.wait would wait forever: this program starts no thread to wake it");
        sleepFor(timeout);
        return 2;
    };

    // ---- the async runtime: MLIR's (mlirAsyncRuntime*), on the one thread a wasm program has ----
    //
    // The native runtime (TypeScriptAsyncRuntime, lib/AsyncRuntimeCommon.inc) runs an async task -
    // mlirAsyncRuntimeExecute, a coroutine's resume - on a thread pool, and blocks a thread that
    // awaits until what it awaits is ready. Here a task goes on a queue, and a blocking await runs
    // the queue until what it awaits is ready; main's end runs what is left. What happens when a
    // token, value or group becomes ready is as native: its awaiters run right there. Tokens, values
    // and groups are blocks of this heap (their addresses are the handles the program holds) with
    // reference counts; a value's storage is a block of its own.
    const asyncObjects = new Map();
    const asyncTasks = [];
    const callResume = (handle, resume) => functionAt(resume)(handle);
    const runAsyncTask = () => { const task = asyncTasks.shift(); task(); };
    const createAsync = (object) => { const p = malloc(8); asyncObjects.set(p, object); return p; };
    const asyncObject = (p) =>
    {
        const object = asyncObjects.get(N(p));
        if (!object) throw new Error(`async runtime: ${N(p)} is not a live token, value or group`);
        return object;
    };
    const dropAsyncRef = (p, count) =>
    {
        const object = asyncObject(p);
        object.refs -= count;
        if (object.refs > 0) return;
        asyncObjects.delete(N(p));
        if (object.storage) free(object.storage);
        free(N(p));
    };
    // available or error, its awaiters run; the reference kept for the task that completes it goes
    const completeAsync = (p, error) =>
    {
        const object = asyncObject(p);
        object.ready = true;
        object.error = error;
        const awaiters = object.awaiters.splice(0);
        for (const awaiter of awaiters) awaiter();
        dropAsyncRef(p, 1);
    };
    const awaitAsync = (isReady) =>
    {
        while (!isReady())
        {
            if (!asyncTasks.length) throw new Error("async runtime: an await nothing will complete (no task left to run)");
            runAsyncTask();
        }
    };
    const awaitAsyncAndExecute = (isReady, awaiters, handle, resume) =>
    {
        if (isReady()) callResume(handle, resume); else awaiters.push(() => callResume(handle, resume));
    };

    // ---- printf ----

    // C's %e: at least two exponent digits
    const expForm = (v, prec, upper) =>
    {
        let s = v.toExponential(prec).replace(/e([+-])(\d)$/, "e$10$2");
        return upper ? s.toUpperCase() : s;
    };

    const stripZeros = (s) =>
    {
        if (s.indexOf(".") < 0) return s;
        const e = s.search(/[eE]/);
        let mantissa = e < 0 ? s : s.slice(0, e);
        const exp = e < 0 ? "" : s.slice(e);
        mantissa = mantissa.replace(/0+$/, "").replace(/\.$/, "");
        return mantissa + exp;
    };

    const fixedForm = (v, prec) =>
    {
        if (prec <= 100 && Math.abs(v) < 1e21) return v.toFixed(prec);
        // toFixed gives exponent notation from 1e21 on; C prints every digit
        let s = BigInt(Math.trunc(v)).toString();
        if (v < 0 && s[0] !== "-") s = "-" + s;
        return prec > 0 ? s + "." + "0".repeat(prec) : s;
    };

    const hexFloat = (v, prec, upper) =>
    {
        if (v === 0) return (Object.is(v, -0) ? "-" : "") + "0x0p+0";
        const sign = v < 0 ? "-" : "";
        v = Math.abs(v);
        const buf = new DataView(new ArrayBuffer(8));
        buf.setFloat64(0, v);
        const bits = buf.getBigUint64(0);
        let exp = Number((bits >> 52n) & 0x7ffn);
        let mant = bits & 0xfffffffffffffn;
        let lead = 1n;
        if (exp === 0) { lead = 0n; exp = -1022; } else exp -= 1023;
        let hex = mant.toString(16).padStart(13, "0");
        if (prec === undefined) hex = hex.replace(/0+$/, "");
        else hex = hex.slice(0, prec).padEnd(prec, "0");
        const s = `${sign}0x${lead}${hex ? "." + hex : ""}p${exp >= 0 ? "+" : ""}${exp}`;
        return upper ? s.toUpperCase().replace("0X", "0X") : s;
    };

    const formatFloat = (v, conv, prec, alt) =>
    {
        const upper = conv === conv.toUpperCase();
        if (!isFinite(v))
        {
            const s = isNaN(v) ? "nan" : (v < 0 ? "-inf" : "inf");
            return upper ? s.toUpperCase() : s;
        }

        switch (conv.toLowerCase())
        {
            case "f": return fixedForm(v, prec ?? 6);
            case "e": return expForm(v, prec ?? 6, upper);
            case "a": return hexFloat(v, prec, upper);
            case "g":
            {
                let p = prec ?? 6;
                if (p === 0) p = 1;
                if (v === 0) return alt ? (0).toFixed(p - 1) : (Object.is(v, -0) ? "-0" : "0");
                const x = Number(v.toExponential(p - 1).split("e")[1]);
                let s = (p > x && x >= -4) ? fixedForm(v, p - 1 - x) : expForm(v, p - 1, upper);
                return alt ? s : stripZeros(s);
            }
        }

        return String(v);
    };

    // C's printf over a format and the wasm vararg buffer: each argument at its own alignment
    const format = (fmt, va) =>
    {
        va = N(va);
        const view = dv();
        const ptrSize = is64 ? 8 : 4;
        const take = (size, kind) =>
        {
            va = Math.ceil(va / size) * size;
            let v;
            if (kind === "f") v = view.getFloat64(va, true);
            else if (size === 8) v = kind === "u" ? view.getBigUint64(va, true) : view.getBigInt64(va, true);
            else v = kind === "u" ? view.getUint32(va, true) : view.getInt32(va, true);
            va += size;
            return v;
        };

        let out = "";
        const re = /%([-+ #0]*)(\*|\d+)?(?:\.(\*|\d*))?(hh|h|ll|l|L|z|j|t|q)?([diuoxXcspfFeEgGaAn%])/g;
        let last = 0;
        let m;
        while ((m = re.exec(fmt)) !== null)
        {
            out += fmt.slice(last, m.index);
            last = re.lastIndex;
            let [, flags, width, prec, len, conv] = m;
            if (conv === "%") { out += "%"; continue; }
            if (width === "*") width = take(4, "i");
            if (prec === "*") prec = take(4, "i");
            width = width === undefined ? 0 : Number(width);
            if (width < 0) { flags += "-"; width = -width; }
            prec = prec === undefined ? undefined : (prec === "" ? 0 : Number(prec));
            if (prec !== undefined && prec < 0) prec = undefined;

            const intSize = (len === "ll" || len === "q" || len === "j") ? 8 : (len === "l" || len === "z" || len === "t") ? ptrSize : 4;
            let body;
            let sign = "";
            switch (conv)
            {
                case "d":
                case "i":
                {
                    let v = BigInt(take(intSize, "i"));
                    if (len === "h") v = BigInt.asIntN(16, v);
                    if (len === "hh") v = BigInt.asIntN(8, v);
                    if (v < 0n) { sign = "-"; v = -v; }
                    else if (flags.includes("+")) sign = "+";
                    else if (flags.includes(" ")) sign = " ";
                    body = v.toString();
                    if (prec !== undefined) body = (prec === 0 && v === 0n) ? "" : body.padStart(prec, "0");
                    break;
                }
                case "u":
                case "o":
                case "x":
                case "X":
                {
                    let v = BigInt(take(intSize, "u"));
                    v = BigInt.asUintN(intSize * 8, v);
                    if (len === "h") v = BigInt.asUintN(16, v);
                    if (len === "hh") v = BigInt.asUintN(8, v);
                    body = v.toString(conv === "u" ? 10 : conv === "o" ? 8 : 16);
                    if (conv === "X") body = body.toUpperCase();
                    if (prec !== undefined) body = (prec === 0 && v === 0n) ? "" : body.padStart(prec, "0");
                    if (flags.includes("#") && v !== 0n)
                    {
                        if (conv === "x") sign = "0x";
                        else if (conv === "X") sign = "0X";
                        else if (conv === "o" && body[0] !== "0") body = "0" + body;
                    }
                    break;
                }
                case "c":
                    body = String.fromCharCode(take(4, "i") & 0xff);
                    break;
                case "s":
                {
                    const p = Number(take(ptrSize, "u"));
                    body = p === 0 ? "(null)" : readStr(p);
                    if (prec !== undefined) body = body.slice(0, prec);
                    break;
                }
                case "p":
                    body = "0x" + BigInt(take(ptrSize, "u")).toString(16);
                    break;
                case "n":
                    take(ptrSize, "u");
                    body = "";
                    break;
                default:
                {
                    let v = take(8, "f");
                    body = formatFloat(v, conv, prec, flags.includes("#"));
                    if (body[0] === "-") { sign = "-"; body = body.slice(1); }
                    else if (flags.includes("+")) sign = "+";
                    else if (flags.includes(" ")) sign = " ";
                    break;
                }
            }

            const length = sign.length + body.length;
            if (length < width)
            {
                if (flags.includes("-")) body = body + " ".repeat(width - length);
                else if (flags.includes("0") && conv !== "s" && conv !== "c" && !(prec !== undefined && "diuoxX".includes(conv)) && /^[0-9a-fA-F.]/.test(body))
                    body = "0".repeat(width - length) + body;
                else sign = " ".repeat(width - length) + sign;
            }

            out += sign + body;
        }

        return out + fmt.slice(last);
    };

    // ---- strtod / strtol ----

    const strtod = (str, endPtr) =>
    {
        const p = N(str);
        const s = readLatin1(p);
        const m = /^[ \t\n\v\f\r]*([+-]?(?:0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?\d+)?|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan(?:\([0-9A-Za-z_]*\))?))/i.exec(s);
        let value = 0;
        let used = 0;
        if (m)
        {
            used = m[0].length;
            let t = m[1];
            let sign = 1;
            if (t[0] === "-" || t[0] === "+") { if (t[0] === "-") sign = -1; t = t.slice(1); }
            if (/^inf/i.test(t)) value = Infinity;
            else if (/^nan/i.test(t)) value = NaN;
            else if (/^0x/i.test(t))
            {
                const hm = /^0x([0-9a-f]*)(?:\.([0-9a-f]*))?(?:p([+-]?\d+))?$/i.exec(t);
                const intPart = hm[1] || "0";
                const frac = hm[2] || "";
                value = parseInt(intPart, 16) + (frac ? parseInt(frac, 16) / Math.pow(16, frac.length) : 0);
                value *= Math.pow(2, Number(hm[3] || 0));
            }
            else value = Number(t);
            value *= sign;
        }

        if (N(endPtr) !== 0)
        {
            const view = dv();
            const e = p + used;
            if (is64) view.setBigUint64(N(endPtr), BigInt(e), true); else view.setUint32(N(endPtr), e, true);
        }

        return value;
    };

    const strtol = (str, endPtr, base) =>
    {
        const p = N(str);
        const s = readLatin1(p);
        let i = 0;
        while (/[ \t\n\v\f\r]/.test(s[i] ?? "")) i++;
        let sign = 1n;
        if (s[i] === "+" || s[i] === "-") { if (s[i] === "-") sign = -1n; i++; }
        if ((base === 0 || base === 16) && s[i] === "0" && /[xX]/.test(s[i + 1] ?? "") && /[0-9a-fA-F]/.test(s[i + 2] ?? "")) { i += 2; base = 16; }
        else if (base === 0 && s[i] === "0") base = 8;
        else if (base === 0) base = 10;
        const start = i;
        let v = 0n;
        for (; i < s.length; i++)
        {
            const d = parseInt(s[i], 36);
            if (isNaN(d) || d >= base) break;
            v = v * BigInt(base) + BigInt(d);
        }

        const used = i === start ? 0 : i;
        if (N(endPtr) !== 0)
        {
            const view = dv();
            if (is64) view.setBigUint64(N(endPtr), BigInt(p + used), true); else view.setUint32(N(endPtr), p + used, true);
        }

        v *= sign;
        if (v > 2147483647n) return 2147483647;
        if (v < -2147483648n) return -2147483648;
        return Number(v);
    };

    // strtoll / strtoull: strtol's parse, clamped to 64 bits; a BigInt
    const strtolWide = (str, endPtr, base, signed) =>
    {
        const p = N(str);
        const s = readLatin1(p);
        const m = /^[ \t\n\v\f\r]*([+-]?)(0[xX](?=[0-9a-fA-F]))?([0-9a-zA-Z]*)/.exec(s);
        let radix = base;
        let digits = m[3];
        if (m[2] && (radix === 0 || radix === 16)) radix = 16;
        else if (radix === 0) radix = digits[0] === "0" ? 8 : 10;
        let v = 0n, used = 0;
        let i = 0;
        for (; i < digits.length; i++)
        {
            const d = parseInt(digits[i], 36);
            if (isNaN(d) || d >= radix) break;
            v = v * BigInt(radix) + BigInt(d);
        }

        if (i > 0) used = m[0].length - (digits.length - i);
        if (m[1] === "-") v = -v;
        if (N(endPtr) !== 0)
        {
            const view = dv();
            if (is64) view.setBigUint64(N(endPtr), BigInt(p + used), true); else view.setUint32(N(endPtr), p + used, true);
        }

        if (signed) return v > 0x7fffffffffffffffn ? 0x7fffffffffffffffn : v < -0x8000000000000000n ? -0x8000000000000000n : v;
        return BigInt.asUintN(64, v);
    };

    // a string that stays: strerror's result
    const staticStrings = new Map();
    const staticString = (s) =>
    {
        if (!staticStrings.has(s)) staticStrings.set(s, mallocBytesZ(utf8Encoder.encode(s)));
        return staticStrings.get(s);
    };

    // ---- time ----

    const readI64 = (p) => dv().getBigInt64(N(p), true);
    const TM_FIELDS = 9;
    const readTm = (p) => { p = N(p); const v = dv(); const t = []; for (let i = 0; i < TM_FIELDS; i++) t.push(v.getInt32(p + i * 4, true)); return t; };
    const writeTm = (p, t) => { p = N(p); const v = dv(); for (let i = 0; i < TM_FIELDS; i++) v.setInt32(p + i * 4, t[i], true); };
    // [sec, min, hour, mday, mon, year - 1900, wday, yday, isdst]
    const tmOf = (date, utc) =>
    {
        const g = (name) => date[(utc ? "getUTC" : "get") + name]();
        const year = g("FullYear");
        const startOfYear = utc ? Date.UTC(year, 0, 1) : new Date(year, 0, 1).getTime();
        const startOfDay = utc ? Date.UTC(year, g("Month"), g("Date")) : new Date(year, g("Month"), g("Date")).getTime();
        const yday = Math.round((startOfDay - startOfYear) / 86400000);
        return [g("Seconds"), g("Minutes"), g("Hours"), g("Date"), g("Month"), year - 1900, g("Day"), yday, utc ? 0 : (isDst(date) ? 1 : 0)];
    };
    const standardOffset = (year) => Math.max(new Date(year, 0, 1).getTimezoneOffset(), new Date(year, 6, 1).getTimezoneOffset());
    const isDst = (date) => date.getTimezoneOffset() < standardOffset(date.getFullYear());
    const dateOfTm = (t, utc) =>
    {
        const [sec, min, hour, mday, mon, year] = t;
        const d = new Date(0);
        if (utc) { d.setUTCFullYear(year + 1900, mon, mday); d.setUTCHours(hour, min, sec, 0); }
        else { d.setFullYear(year + 1900, mon, mday); d.setHours(hour, min, sec, 0); }
        return d;
    };
    const pad = (n, w = 2, c = "0") => String(n).padStart(w, c);
    const asctime = (t) => `${WEEKDAYS[t[6]].slice(0, 3)} ${MONTHS[t[4]].slice(0, 3)} ${pad(t[3], 2, " ")} ${pad(t[2])}:${pad(t[1])}:${pad(t[0])} ${t[5] + 1900}\n`;
    const zoneOf = (t) =>
    {
        // a tm from gmtime has tm_isdst 0 and is read as UTC by glibc's %z/%Z only with tm_gmtoff;
        // here every tm is local unless it is the UTC one gmtime_r gave
        const d = dateOfTm(t, false);
        const offset = -d.getTimezoneOffset();
        const sign = offset < 0 ? "-" : "+";
        const z = `${sign}${pad(Math.floor(Math.abs(offset) / 60))}${pad(Math.abs(offset) % 60)}`;
        let name = "";
        try { name = new Intl.DateTimeFormat("en-US", { timeZoneName: "short" }).formatToParts(d).find((x) => x.type === "timeZoneName")?.value ?? ""; } catch { }
        return { z, name };
    };
    const strftime = (fmt, t) =>
    {
        const [sec, min, hour, mday, mon, year, wday, yday] = t;
        const Y = year + 1900;
        return fmt.replace(/%([EO]?)([a-zA-Z%])/g, (all, mod, c) =>
        {
            switch (c)
            {
                case "a": return WEEKDAYS[wday].slice(0, 3);
                case "A": return WEEKDAYS[wday];
                case "b": case "h": return MONTHS[mon].slice(0, 3);
                case "B": return MONTHS[mon];
                case "c": return asctime(t).slice(0, -1);
                case "C": return pad(Math.floor(Y / 100));
                case "d": return pad(mday);
                case "D": return `${pad(mon + 1)}/${pad(mday)}/${pad(Y % 100)}`;
                case "e": return pad(mday, 2, " ");
                case "F": return `${Y}-${pad(mon + 1)}-${pad(mday)}`;
                case "H": return pad(hour);
                case "I": return pad(hour % 12 === 0 ? 12 : hour % 12);
                case "j": return pad(yday + 1, 3);
                case "k": return pad(hour, 2, " ");
                case "l": return pad(hour % 12 === 0 ? 12 : hour % 12, 2, " ");
                case "m": return pad(mon + 1);
                case "M": return pad(min);
                case "n": return "\n";
                case "p": return hour < 12 ? "AM" : "PM";
                case "P": return hour < 12 ? "am" : "pm";
                case "r": return `${pad(hour % 12 === 0 ? 12 : hour % 12)}:${pad(min)}:${pad(sec)} ${hour < 12 ? "AM" : "PM"}`;
                case "R": return `${pad(hour)}:${pad(min)}`;
                case "S": return pad(sec);
                case "t": return "\t";
                case "T": return `${pad(hour)}:${pad(min)}:${pad(sec)}`;
                case "u": return String(wday === 0 ? 7 : wday);
                case "w": return String(wday);
                case "x": return `${pad(mon + 1)}/${pad(mday)}/${pad(Y % 100)}`;
                case "X": return `${pad(hour)}:${pad(min)}:${pad(sec)}`;
                case "y": return pad(Y % 100);
                case "Y": return String(Y);
                case "z": return zoneOf(t).z;
                case "Z": return zoneOf(t).name;
                case "%": return "%";
                default: return all;
            }
        });
    };

    // ---- regex: std::regex's results, by handle ----

    const matches = new Map();
    let nextMatch = 1;
    const jsFlags = (flags) => "d" + (flags.includes("i") ? "i" : "") + (flags.includes("m") ? "m" : "") + (flags.includes("s") ? "s" : "");
    // the search starts at `position` of the text, whose characters before it `^` and `\b` look at; the match's places
    // are counted from there, and `text` is what is after it, as std::cmatch's are
    // (characters, not bytes, are what a pattern matches: `/./` of "é" is all of it, `[\u0300-\u036f]` one character, as the
    // library's own engine has it. The text and the pattern are read as UTF-8 and matched as JavaScript does, and the match is
    // told in bytes. A text that is no UTF-8 - a part of a character - is matched by its bytes)
    const fatalDecoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
    const fromUtf8 = (bytes) =>
    {
        // eslint-disable-next-line no-control-regex
        if (/^[\x00-\x7f]*$/.test(bytes)) return bytes;
        try { return fatalDecoder.decode(Uint8Array.from(bytes, (c) => c.charCodeAt(0))); } catch { return null; }
    };
    const toUtf8 = (text) =>
    {
        // eslint-disable-next-line no-control-regex
        if (/^[\x00-\x7f]*$/.test(text)) return text;
        let bytes = "";
        for (const byte of utf8Encoder.encode(text)) bytes += String.fromCharCode(byte);
        return bytes;
    };
    const characterRegExp = (source, flags, text) =>
    {
        const plain = "g" + jsFlags(flags);
        const pairs = /[\ud800-\udfff]/;
        if (flags.includes("u") || flags.includes("v") || /\\[pP]\{|\\u\{/.test(source) || pairs.test(source) || pairs.test(text))
        {
            // (a pattern "u" is too strict for is taken as it is)
            try { return new RegExp(source, plain + "u"); } catch { /* as below */ }
        }

        return new RegExp(source, plain);
    };
    // What is made of a text, kept for the next search of the same one: a loop of exec, a match, a split search one text
    // from one place after another, and each search made its characters of all its bytes again and counted the bytes
    // before every place it told (a test of 3000 matches in a text ran for 20 seconds, over the limit on a runner).
    // `byteAt`: the byte each UTF-16 unit of `characters` starts at; `unitAt`: the unit each byte is of. Neither of an
    // ASCII text, where they are the same number.
    let searched = { text: null };
    const searchedText = (text) =>
    {
        if (searched.text === text) return searched;
        const characters = fromUtf8(text);
        let byteAt = null, unitAt = null;
        if (characters !== null && characters.length !== text.length)
        {
            byteAt = new Uint32Array(characters.length + 1);
            unitAt = new Uint32Array(text.length + 1);
            let byte = 0;
            for (let unit = 0; unit < characters.length;)
            {
                const code = characters.codePointAt(unit);
                const units = code > 0xffff ? 2 : 1, bytes = code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;
                for (let k = 0; k < units; k++) byteAt[unit + k] = byte;
                for (let k = 0; k < bytes; k++) unitAt[byte + k] = unit;
                unit += units;
                byte += bytes;
            }

            byteAt[characters.length] = byte;
            unitAt[text.length] = characters.length;
        }

        return (searched = { text, characters, byteAt, unitAt, patterns: new Map() });
    };
    const searchFrom = (expr, flags, s, position) =>
    {
        const from = N(position), text = readLatin1(s);
        const kept = searchedText(text);
        const source = fromUtf8(readLatin1(expr)), characters = kept.characters;
        if (source !== null && characters !== null)
        {
            // (from inside a character: the next one)
            let start = from;
            while (start < text.length && (text.charCodeAt(start) & 0xc0) === 0x80) start++;
            const flagsText = readStr(flags), patternKey = flagsText + "/" + source;
            let re = kept.patterns.get(patternKey);
            if (!re) kept.patterns.set(patternKey, re = characterRegExp(source, flagsText, characters));
            start = Math.min(start, text.length);
            re.lastIndex = kept.unitAt ? kept.unitAt[start] : start;
            const found = re.exec(characters);
            if (!found) return null;
            const place = (at) => (kept.byteAt ? kept.byteAt[at] : at) - from;
            const m = Array.from(found, (part) => part === undefined ? undefined : toUtf8(part));
            m.index = place(found.index);
            m.indices = found.indices.map((at) => at && [place(at[0]), place(at[1])]);
            return { m, text: text.slice(from) };
        }

        const re = new RegExp(readLatin1(expr), "g" + jsFlags(readStr(flags)));
        re.lastIndex = from;
        const m = re.exec(text);
        if (!m) return null;
        m.index -= from;
        m.indices = m.indices.map((at) => at && [at[0] - from, at[1] - from]);
        return { m, text: text.slice(from) };
    };
    const regexError = (e) => { write(2, `Some other regex exception happened.\n${e.message}\n`); };
    // std::match_results::format, ECMAScript rules: $&, $n, $nn, $`, $', $$
    const formatMatch = (m, s, replacement) =>
        replacement.replace(/\$(\$|&|`|'|\d{1,2})/g, (all, x) =>
        {
            if (x === "$") return "$";
            if (x === "&") return m[0];
            if (x === "`") return s.slice(0, m.index);
            if (x === "'") return s.slice(m.index + m[0].length);
            let n = Number(x);
            if (x.length === 2 && n >= m.length) { n = Number(x[0]); return (n < m.length ? (m[n] ?? "") : all.slice(0, 2)) + x[1]; }
            return n < m.length ? (m[n] ?? "") : all;
        });
    const mallocBytesZ = (bytes) => { const p = malloc(bytes.length + 1); writeBytesZ(p, bytes, bytes.length + 1); return p; };

    // ---- http: no network from a wasm program; every request fails ----

    const responses = new Map();
    let nextResponse = 1;

    // ---- process and fs (Node) ----

    let result = "";
    let resultBytes = new Uint8Array(0);
    let stopDepth = 0;
    const consoleTimers = new Map();
    const consoleCounts = new Map();
    let entries = [];
    const setResult = (bytes) => { resultBytes = typeof bytes === "string" ? utf8Encoder.encode(bytes) : bytes; return resultBytes.length; };
    const fsFail = (e, op, path, dest) =>
    {
        // Node words a few errors of its own (fs.rmSync of a directory: ERR_FS_EISDIR, "Path is a
        // directory: rm returned EISDIR (is a directory) ..."): the system error is in them
        const nodeError = /^ERR_FS_(E[A-Z]+)$/.exec(e?.code ?? "");
        const code = nodeError ? nodeError[1] : (e?.code ?? "EIO");
        const text = nodeError
            ? (/\(([^)]*)\)/.exec(e.message)?.[1] ?? e.message)
            : (e?.message ?? String(e)).replace(/^[A-Z]+: /, "").replace(/, .*$/, "");
        setResult(`${code}: ${text}, ${op}${path !== undefined ? ` '${path}'` : ""}${dest !== undefined ? ` -> '${dest}'` : ""}`);
        return -1;
    };
    // fs.File (the library's wrappers/file.cpp): a handle is a number that names one of these. Its position is kept here, and
    // each read and write says where. A call that fails leaves its message as the handle's text, as a line is, and gives -2
    const files = new Map();
    let lastFile = 0;
    const fileErrors = {
        EBADF: "bad file descriptor", EINVAL: "invalid argument", ESPIPE: "illegal seek", EISDIR: "illegal operation on a directory",
    };
    const fileOf = (handle) => files.get(N(handle));
    const fileText = (f, bytes) => { f.text = typeof bytes === "string" ? utf8Encoder.encode(bytes) : bytes; return f.text.length; };
    const fileFail = (f, e, op) =>
    {
        const code = typeof e === "string" ? e : (e?.code ?? "EIO");
        const text = typeof e === "string" ? fileErrors[code] : (e?.message ?? String(e)).replace(/^[A-Z]+: /, "").replace(/, .*$/, "");
        fileText(f, `${code}: ${text}, ${op} '${f.path}'`);
        return -2;
    };
    const isFilePosition = (at) => Number.isSafeInteger(at) && at >= 0;
    // up to `count` bytes from `at`: fewer at the end only
    const readFile = (f, count, at) =>
    {
        const bytes = new Uint8Array(count);
        let done = 0;
        while (done < count)
        {
            let got = 0;
            try { got = node.fs.readSync(f.fd, bytes, done, count - done, f.seekable ? at + done : null); }
            catch (e) { if (e.code === "EOF") break; if (done === 0) throw e; break; }
            if (got === 0) break;
            done += got;
        }
        return bytes.subarray(0, done);
    };
    // the operations but open: the file, then what it does, whose error is the handle's
    const onFile = (op, action) => (handle, ...rest) =>
    {
        const f = fileOf(handle);
        try { return action(f, ...rest); } catch (e) { return fileFail(f, e, op); }
    };
    const validEnvName = (name) => name.length > 0 && !name.includes("=");
    const invalidEnvName = (op, name) => { setResult(`EINVAL: invalid argument, ${op} '${name}'`); return -1; };
    const needNode = (what) => { if (!node) throw new Error(`${what} needs the Node host`); };

    let stdinLine = new Uint8Array(0);
    const stdinBuffer = { bytes: new Uint8Array(0), pos: 0, eof: false };
    const stdinByte = () =>
    {
        if (stdinBuffer.pos >= stdinBuffer.bytes.length)
        {
            if (stdinBuffer.eof || !node) return -1;
            flush();
            const chunk = new Uint8Array(65536);
            let n = 0;
            try { n = node.fs.readSync(0, chunk, 0, chunk.length, null); } catch (e) { if (e.code === "EAGAIN") return stdinByte(); if (e.code !== "EOF") n = 0; }
            if (n <= 0) { stdinBuffer.eof = true; return -1; }
            stdinBuffer.bytes = chunk.subarray(0, n);
            stdinBuffer.pos = 0;
        }

        return stdinBuffer.bytes[stdinBuffer.pos++];
    };
    const readLine = () =>
    {
        const bytes = [];
        let c;
        let read = false;
        while ((c = stdinByte()) >= 0) { read = true; if (c === 10) break; bytes.push(c); }
        if (!read) return -1;
        if (bytes.length && bytes[bytes.length - 1] === 13) bytes.pop();
        stdinLine = Uint8Array.from(bytes);
        return stdinLine.length;
    };

    const env = {
        // memory
        malloc: (size) => P(malloc(size)),
        calloc: (count, size) => P(calloc(count, size)),
        realloc: (p, size) => P(realloc(p, size)),
        free: (p) => free(p),
        boundedCopy: (dest, destSize, src, count) => { const n = Math.min(N(destSize), N(count)); u8().copyWithin(N(dest), N(src), N(src) + n); },
        memset: (p, value, n) => { u8().fill(value & 0xff, N(p), N(p) + N(n)); return p; },
        memcpy: (d, s, n) => { u8().copyWithin(N(d), N(s), N(s) + N(n)); return d; },
        memmove: (d, s, n) => { u8().copyWithin(N(d), N(s), N(s) + N(n)); return d; },
        memcmp: (a, b, n) => { const m = u8(); a = N(a); b = N(b); for (let i = 0; i < N(n); i++) if (m[a + i] !== m[b + i]) return m[a + i] - m[b + i]; return 0; },

        // strings
        strlen: (p) => P(cstrEnd(N(p)) - N(p)),
        strcmp: (a, b) =>
        {
            const m = u8();
            a = N(a); b = N(b);
            while (m[a] !== 0 && m[a] === m[b]) { a++; b++; }
            return m[a] - m[b];
        },
        strncmp: (a, b, n) =>
        {
            const m = u8();
            a = N(a); b = N(b); n = N(n);
            for (let i = 0; i < n; i++, a++, b++) { if (m[a] !== m[b] || m[a] === 0) return m[a] - m[b]; }
            return 0;
        },
        strcoll: (a, b) => { const x = readStr(a), y = readStr(b); return x < y ? -1 : x > y ? 1 : 0; },
        // the length of the leading run of `p`'s bytes that are in `accept` (BigInt of text skips its white space, #1900)
        strspn: (p, accept) =>
        {
            const m = u8();
            p = N(p); accept = N(accept);
            const set = new Set();
            for (let a = accept; m[a] !== 0; a++) set.add(m[a]);
            let n = 0;
            while (m[p + n] !== 0 && set.has(m[p + n])) n++;
            return P(n);
        },
        strchr: (p, c) =>
        {
            const m = u8();
            p = N(p); c &= 0xff;
            for (; ; p++) { if (m[p] === c) return P(p); if (m[p] === 0) return P(0); }
        },
        strstr: (h, n) =>
        {
            const hs = readLatin1(h), ns = readLatin1(n);
            const i = hs.indexOf(ns);
            return P(i < 0 ? 0 : N(h) + i);
        },
        strcpy: (d, s) => { const n = cstrEnd(N(s)) - N(s); u8().copyWithin(N(d), N(s), N(s) + n + 1); return d; },
        strcat: (d, s) => { const e = cstrEnd(N(d)); const n = cstrEnd(N(s)) - N(s); u8().copyWithin(e, N(s), N(s) + n + 1); return d; },
        tolower: (c) => (c >= 65 && c <= 90 ? c + 32 : c),
        toupper: (c) => (c >= 97 && c <= 122 ? c - 32 : c),
        isspace: (c) => ((c === 32 || (c >= 9 && c <= 13)) ? 1 : 0),
        isdigit: (c) => ((c >= 48 && c <= 57) ? 1 : 0),
        isalpha: (c) => (((c | 32) >= 97 && (c | 32) <= 122) ? 1 : 0),
        atoi: (p) => strtol(p, P(0), 10),
        atof: (p) => strtod(p, P(0)),
        strtod,
        strtol,
        strtoll: (str, endPtr, base) => BigInt(strtolWide(str, endPtr, base, true)),
        strtoull: (str, endPtr, base) => BigInt.asIntN(64, strtolWide(str, endPtr, base, false)),
        strerror: (errnum) => P(staticString(`errno ${errnum}`)),
        getenv: (name) => { const v = node?.process.env[readStr(name)]; return P(v === undefined ? 0 : staticString(v)); },
        qsort: (base, count, size, compare) =>
        {
            base = N(base); count = N(count); size = N(size);
            const cmp = functionAt(compare);
            const items = [];
            for (let i = 0; i < count; i++) items.push(u8().slice(base + i * size, base + (i + 1) * size));
            // each pair is compared in two scratch blocks, as C's qsort hands out pointers into the array
            const a = malloc(size), b = malloc(size);
            items.sort((x, y) => { u8().set(x, a); u8().set(y, b); return cmp(P(a), P(b)); });
            free(a); free(b);
            items.forEach((item, i) => u8().set(item, base + i * size));
        },
        snprintf: (out, n, fmt, va) =>
        {
            const s = format(readStr(fmt), va);
            const bytes = utf8Encoder.encode(s);
            if (N(out) !== 0 && N(n) > 0) writeBytesZ(out, bytes, N(n));
            return bytes.length;
        },
        sprintf: (out, fmt, va) => { const bytes = utf8Encoder.encode(format(readStr(fmt), va)); return writeBytesZ(out, bytes); },
        printf: (fmt, va) => { const s = format(readStr(fmt), va); write(1, s); return s.length; },
        setlocale: () => P(0),

        // output
        puts: (p) => { write(1, readStr(p) + "\n"); return 1; },
        putchar: (c) => { write(1, String.fromCharCode(c)); return c; },
        fflush: () => 0,
        stdio_write: (fd, s, count) => { if (count > 0) writeBytes(fd === 2 ? 2 : 1, bytesOf(N(s), count)); },
        stdio_write_bytes: (fd, s, count) => { if (count > 0) writeBytes(fd === 2 ? 2 : 1, bytesOf(N(s), count)); return Math.max(0, count); },
        stdio_read_line: () => readLine(),
        stdio_line_copy_to: (buffer, count) => { if (N(buffer) && count > 0) u8().set(stdinLine.subarray(0, count), N(buffer)); },
        stdio_read: (buffer, count) =>
        {
            let n = 0;
            const m = u8();
            for (; n < count; n++) { const c = stdinByte(); if (c < 0) break; m[N(buffer) + n] = c; }
            return n;
        },

        // the async runtime (see createAsync)
        mlirAsyncRuntimeCreateToken: () => P(createAsync({ refs: 2, ready: false, error: false, awaiters: [] })),
        mlirAsyncRuntimeCreateValue: (size) =>
        {
            const storage = malloc(Math.max(N(size), 1));
            return P(createAsync({ refs: 2, ready: false, error: false, awaiters: [], storage }));
        },
        mlirAsyncRuntimeCreateGroup: (size) => P(createAsync({ refs: 1, pending: N(size), errors: 0, rank: 0, awaiters: [] })),
        mlirAsyncRuntimeAddTokenToGroup: (tokenPtr, groupPtr) =>
        {
            const token = asyncObject(tokenPtr);
            const group = asyncObject(groupPtr);
            const rank = group.rank++;
            group.pending++;
            const onTokenReady = () =>
            {
                if (token.error) group.errors++;
                if (--group.pending === 0) for (const awaiter of group.awaiters.splice(0)) awaiter();
            };
            if (token.ready)
            {
                onTokenReady();
            }
            else
            {
                group.refs++;
                token.awaiters.push(() => { onTokenReady(); dropAsyncRef(groupPtr, 1); });
            }

            return BigInt(rank);
        },
        mlirAsyncRuntimeAddRef: (p, count) => { asyncObject(p).refs += Number(count); },
        mlirAsyncRuntimeDropRef: (p, count) => dropAsyncRef(p, Number(count)),
        mlirAsyncRuntimeEmplaceToken: (p) => completeAsync(p, false),
        mlirAsyncRuntimeEmplaceValue: (p) => completeAsync(p, false),
        mlirAsyncRuntimeSetTokenError: (p) => completeAsync(p, true),
        mlirAsyncRuntimeSetValueError: (p) => completeAsync(p, true),
        mlirAsyncRuntimeIsTokenError: (p) => (asyncObject(p).error ? 1 : 0),
        mlirAsyncRuntimeIsValueError: (p) => (asyncObject(p).error ? 1 : 0),
        mlirAsyncRuntimeIsGroupError: (p) => (asyncObject(p).errors > 0 ? 1 : 0),
        mlirAsyncRuntimeAwaitToken: (p) => { const token = asyncObject(p); awaitAsync(() => token.ready); },
        mlirAsyncRuntimeAwaitValue: (p) => { const value = asyncObject(p); awaitAsync(() => value.ready); },
        mlirAsyncRuntimeAwaitAllInGroup: (p) => { const group = asyncObject(p); awaitAsync(() => group.pending === 0); },
        mlirAsyncRuntimeGetValueStorage: (p) => P(asyncObject(p).storage),
        mlirAsyncRuntimeExecute: (handle, resume) => { asyncTasks.push(() => callResume(handle, resume)); },
        mlirAsyncRuntimeAwaitTokenAndExecute: (p, handle, resume) =>
        {
            const token = asyncObject(p);
            awaitAsyncAndExecute(() => token.ready, token.awaiters, handle, resume);
        },
        mlirAsyncRuntimeAwaitValueAndExecute: (p, handle, resume) =>
        {
            const value = asyncObject(p);
            awaitAsyncAndExecute(() => value.ready, value.awaiters, handle, resume);
        },
        mlirAsyncRuntimeAwaitAllInGroupAndExecute: (p, handle, resume) =>
        {
            const group = asyncObject(p);
            awaitAsyncAndExecute(() => group.pending === 0, group.awaiters, handle, resume);
        },
        // (the misspelling is MLIR's)
        mlirAsyncRuntimGetNumWorkerThreads: () => 1n,
        mlirAsyncRuntimePrintCurrentThreadId: () => write(1, "Current thread id: 0\n"),
        // a coroutine frame; this heap's blocks are 16-byte aligned, and frames ask for less
        aligned_alloc: (alignment, size) =>
        {
            if (N(alignment) > ALIGN) throw new Error(`aligned_alloc: an alignment of ${N(alignment)} (the heap gives ${ALIGN})`);
            return P(malloc(N(size)));
        },

        // C++ exceptions, as a C++ runtime keeps them. A throw is a WebAssembly.Exception of the
        // module's __cpp_exception tag carrying the thrown object's address; tslang's catches
        // (WasmExceptionPass) catch that tag, ask here for the type_info the object was thrown with,
        // and begin and end handling it here.
        __cxa_allocate_exception: (size) => P(malloc(size)),
        __cxa_free_exception: (p) => free(p),
        // As libc++abi does it: an exception being handled has a handler count, negative once it
        // is rethrown. A catch of the exception already innermost does not stack it again, and the
        // last end of a catch destroys it unless it was rethrown, when it lives on to its next catch.
        __cxa_throw: (object, type) =>
        {
            exceptions.set(N(object), { type, handlers: 0 });
            throw new WebAssembly.Exception(cppExceptionTag, [object]);
        },
        __tslang_wasm_exception_type: (object) => exceptions.get(N(object))?.type ?? P(0),
        __cxa_begin_catch: (object) =>
        {
            const exception = exceptions.get(N(object));
            if (exception)
            {
                exception.handlers = Math.abs(exception.handlers) + 1;
                if (handled[handled.length - 1] !== N(object)) handled.push(N(object));
            }

            return object;
        },
        __cxa_current_exception_type: () => (handled.length ? exceptions.get(handled[handled.length - 1])?.type : undefined) ?? P(0),
        __cxa_end_catch: () =>
        {
            if (!handled.length) return;
            const object = handled[handled.length - 1];
            const exception = exceptions.get(object);
            if (exception.handlers < 0)
            {
                if (++exception.handlers === 0) handled.pop();
                return;
            }

            if (--exception.handlers === 0)
            {
                handled.pop();
                exceptions.delete(object);
                free(object);
            }
        },
        __cxa_rethrow: () =>
        {
            if (!handled.length) throw new Error("rethrow with no exception being handled");
            const object = handled[handled.length - 1];
            const exception = exceptions.get(object);
            exception.handlers = -exception.handlers;
            throw new WebAssembly.Exception(cppExceptionTag, [P(object)]);
        },
        __assert_fail: (msg, file, line, fn) => { throw new Error(`Assertion failed: ${readStr(msg)}, file ${readStr(file)}, line ${line}`); },
        abort: () => { throw new Error("abort()"); },
        exit: (code) => { throw new ExitSignal(code); },

        // math
        acos: Math.acos, acosh: Math.acosh, asin: Math.asin, asinh: Math.asinh, atan: Math.atan, atan2: Math.atan2, atanh: Math.atanh,
        cbrt: Math.cbrt, cos: Math.cos, cosh: Math.cosh, exp: Math.exp, expm1: Math.expm1, log: Math.log, log10: Math.log10,
        log1p: Math.log1p, log2: Math.log2, pow: Math.pow, sin: Math.sin, sinh: Math.sinh, tan: Math.tan, tanh: Math.tanh,
        sqrt: Math.sqrt, floor: Math.floor, ceil: Math.ceil, trunc: Math.trunc, fabs: Math.abs, hypot: Math.hypot,
        // C's round: halves away from zero (Math.round takes them up)
        round: (x) => (x < 0 ? -Math.round(-x) : Math.round(x)),
        fmod: (x, y) => x % y,
        // x * 2^e, which LLVM makes of `pow(2, e)` (the default library's float16 code): in two steps, so that
        // a scale 2^e alone would overflow or underflow (e beyond -1022..1023) still gives the product
        ldexp: (x, e) => { const h = e >> 1; return x * Math.pow(2, h) * Math.pow(2, e - h); },
        ldexpf: (x, e) => { const h = e >> 1; return Math.fround(x * Math.pow(2, h) * Math.pow(2, e - h)); },
        // f16 conversions, compiler-rt's builtins on the other targets (TypeScriptAsyncRuntime's HalfTrunc*.c
        // and HalfExtend*.c): a half is its 16 bits in an i32. A Float16Array rounds to nearest, ties to even,
        // from the double itself, so a float or double is narrowed once, not through a float first.
        __truncdfhf2: (x) => halfBits(x),
        __truncsfhf2: (x) => halfBits(x),
        __extendhfsf2: (h) => halfValue(h),
        __extendhfdf2: (h) => halfValue(h),
        // C's fmin and fmax (LLVM's minnum and maxnum, which wasm's own f32.min/f64.min are not, so LLVM calls these
        // for them: a float Atomics.max on an array, say): a NaN is ignored where the other operand is a number, and
        // -0 is below +0. Math.min and Math.max give NaN for a NaN
        fmin: (x, y) => cMinMax(x, y, false), fmax: (x, y) => cMinMax(x, y, true),
        fminf: (x, y) => cMinMax(x, y, false), fmaxf: (x, y) => cMinMax(x, y, true),
        abs: (x) => (x < 0 ? -x | 0 : x),
        labs: (x) => (typeof x === "bigint" ? (x < 0n ? -x : x) : (x < 0 ? -x | 0 : x)),
        llabs: (x) => (x < 0n ? -x : x),
        rand: () => Math.floor(Math.random() * 2147483648),
        srand: () => { },

        // time
        // sleep(ms) blocks, as on the other targets: Atomics.wait where the thread may block (Node),
        // else (a browser's main thread) a busy wait
        std_this_thread_sleep_for: (ms) => sleepFor(N(ms)),

        // threads (Thread.spawn, Worker): each a worker running the module on the program's shared
        // memory - see runThread. Under Node only: a browser could not block its main thread in join.
        tslang_thread_spawn: (entry, arg) =>
        {
            if (!node?.worker_threads) throw new Error("threads need the Node host (its worker_threads)");
            if (!sharedMemory) throw new Error("a thread needs a shared memory: this module was not linked for threads");
            const control = malloc(16);
            u8().fill(0, control, control + 16);
            const stack = malloc(THREAD_STACK);
            const tlsSize = N(instance.exports.__tls_size?.value ?? 0);
            const tls = tlsSize ? malloc(tlsSize) : 0;
            const worker = new node.worker_threads.Worker(new URL("./thread.mjs", import.meta.url), {
                workerData: {
                    module: compiledModule, memory, memoryType: moduleMemoryType, args,
                    entry: N(entry), arg: N(arg), control, stackTop: stackTopOf(stack), tls,
                },
            });
            worker.unref();
            threads.set(control, { worker, stack, tls });
            return P(control);
        },
        tslang_thread_join: (handle) =>
        {
            const control = N(handle);
            const i32 = new Int32Array(buffer(), control, 3);
            if (Atomics.load(i32, 0) === 0) flush();
            while (Atomics.load(i32, 0) === 0) Atomics.wait(i32, 0, 0);
            const ended = i32[1], code = i32[2];
            const thread = threads.get(control);
            threads.delete(control);
            if (thread) { free(thread.stack); free(thread.tls); }
            free(control);
            // exit() on a thread ends the program, as it does natively; a trap ends it too
            if (ended === THREAD_EXITED) throw new ExitSignal(code);
            if (ended === THREAD_FAILED) throw new Error("a thread failed (its error is above)");
        },
        tslang_thread_hardware_concurrency: () => node?.os?.availableParallelism?.() ?? globalThis.navigator?.hardwareConcurrency ?? 1,

        // Atomics.wait / notify: 0 "ok", 1 "not-equal", 2 "timed-out". On an unshared memory nothing
        // else runs: a wait sees the value, then sleeps out its timeout.
        tslang_atomics_wait32: (address, expected, timeoutMs) => atomicsWait(Int32Array, N(address), expected, timeoutMs),
        tslang_atomics_wait64: (address, expected, timeoutMs) => atomicsWait(BigInt64Array, N(address), expected, timeoutMs),
        tslang_atomics_notify: (address, count) =>
            sharedMemory ? Atomics.notify(new Int32Array(buffer()), N(address) / 4, count < 0 ? undefined : count) : 0,
        time: (p) => { const t = BigInt(Math.floor(Date.now() / 1000)); if (N(p) !== 0) dv().setBigInt64(N(p), t, true); return t; },
        tslang_wasm_now: () => Date.now(),
        tslang_wasm_timezone: () => standardOffset(new Date().getFullYear()) * 60,
        gmtime_r: (timePtr, tmPtr) => { writeTm(tmPtr, tmOf(new Date(Number(readI64(timePtr)) * 1000), true)); return tmPtr; },
        localtime_r: (timePtr, tmPtr) => { writeTm(tmPtr, tmOf(new Date(Number(readI64(timePtr)) * 1000), false)); return tmPtr; },
        timegm: (tmPtr) => { const d = dateOfTm(readTm(tmPtr), true); return isNaN(d.getTime()) ? -1n : BigInt(Math.floor(d.getTime() / 1000)); },
        mktime: (tmPtr) => { const d = dateOfTm(readTm(tmPtr), false); return isNaN(d.getTime()) ? -1n : BigInt(Math.floor(d.getTime() / 1000)); },
        ctime_r: (timePtr, buffer) => { writeStrZ(buffer, asctime(tmOf(new Date(Number(readI64(timePtr)) * 1000), false)), 26); return buffer; },
        asctime_r: (tmPtr, buffer) => { writeStrZ(buffer, asctime(readTm(tmPtr)), 26); return buffer; },
        strftime: (out, max, fmt, tmPtr) =>
        {
            const bytes = utf8Encoder.encode(strftime(readStr(fmt), readTm(tmPtr)));
            if (bytes.length + 1 > N(max)) { if (N(max) > 0) u8()[N(out)] = 0; return P(0); }
            return P(writeBytesZ(out, bytes, N(max)));
        },
        parse_date: (p) => { const t = Date.parse(readStr(p)); return isNaN(t) ? -1n : BigInt(t); },

        // regex (regex.cpp)
        // 0 of a pattern the engine takes, else the library's code of why not (regexpProblem in its lib.ts): asked of
        // JavaScript's own RegExp, with its "u" mode for a property escape, whose name only that mode checks
        regexp_check: (expr, flags) =>
        {
            const source = fromUtf8(readLatin1(expr)) ?? readLatin1(expr);
            try
            {
                new RegExp(source, jsFlags(readStr(flags)) + (/\\[pP]\{/.test(source) ? "u" : ""));
                return 0;
            }
            catch (e)
            {
                const message = String(e?.message ?? e);
                const codes = [[/property name/i, 100], [/unterminated character class/i, 5], [/unterminated group|unmatched/i, 6],
                    [/nothing to repeat/i, 11], [/out of order in \{\}/i, 8], [/incomplete quantifier/i, 7],
                    [/range out of order/i, 9], [/escape/i, 3], [/back ?reference/i, 4], [/too large/i, 10]];
                for (const [pattern, code] of codes) if (pattern.test(message)) return code;
                return 12;
            }
        },
        // String.prototype.normalize (TypeScriptCompiler#1979): form 0 NFC, 1 NFD, 2 NFKC, 3 NFKD; a new text, freed by
        // regexp_free_string
        string_normalize: (s, form) => P(mallocBytesZ(utf8Encoder.encode(readStr(s).normalize(["NFC", "NFD", "NFKC", "NFKD"][form] ?? "NFC")))),
        regexp_test: (expr, flags, s, position) =>
        {
            try
            {
                const found = searchFrom(expr, flags, s, position);
                return found ? found.m.index + found.m[0].length : -1;
            }
            catch (e) { regexError(e); return -1; }
        },
        regexp_exec: (expr, flags, s, position, cm) =>
        {
            try
            {
                const found = searchFrom(expr, flags, s, position);
                if (!found) return P(0);
                let handle = N(cm);
                if (handle === 0) handle = nextMatch++;
                matches.set(handle, found);
                return P(handle);
            }
            catch (e) { regexError(e); return P(0); }
        },
        regexp_match_results_size: (cm) => P(matches.get(N(cm)).m.length),
        regexp_match_results_prefix_length: (cm) => P(matches.get(N(cm)).m.index),
        regexp_match_results_suffix_position: (cm) => { const { m } = matches.get(N(cm)); return P(m.index + m[0].length); },
        regexp_match_results_sub_match_str_length: (cm, i) => P((matches.get(N(cm)).m[N(i)] ?? "").length),
        regexp_match_results_sub_match_str_copy_to: (cm, i, buffer, count) => { const b = latin1Bytes(matches.get(N(cm)).m[N(i)] ?? ""); u8().set(b.subarray(0, N(count)), N(buffer)); },
        // 1 of a group that took part in the match: one that did not is undefined (TypeScriptCompiler#2125)
        regexp_match_results_sub_match_matched: (cm, i) => (matches.get(N(cm)).m[N(i)] === undefined ? 0 : 1),
        regexp_match_results_sub_match_position: (cm, i) => { const { m } = matches.get(N(cm)); const ix = m.indices[N(i)]; return P(ix ? ix[0] : m.index + m[0].length); },
        regexp_match_results_sub_match_length: (cm, i) => P((matches.get(N(cm)).m[N(i)] ?? "").length),
        regexp_match_results_format: (cm, replacement) => { const { m, text } = matches.get(N(cm)); return P(mallocBytesZ(latin1Bytes(formatMatch(m, text, readLatin1(replacement))))); },
        regexp_replace: (expr, flags, s, replacement) =>
        {
            try
            {
                const source = fromUtf8(readLatin1(expr)), characters = fromUtf8(readLatin1(s)), given = fromUtf8(readLatin1(replacement));
                const areCharacters = source !== null && characters !== null && given !== null;
                const text = areCharacters ? characters : readLatin1(s);
                const repl = areCharacters ? given : readLatin1(replacement);
                const re = areCharacters ? characterRegExp(source, readStr(flags), text)
                    : new RegExp(readLatin1(expr), "g" + jsFlags(readStr(flags)));
                const result = text.replace(re, (...a) =>
                {
                    const groupsAt = typeof a[a.length - 1] === "object" ? a.length - 3 : a.length - 2;
                    const m = a.slice(0, groupsAt);
                    m.index = a[groupsAt];
                    return formatMatch(m, text, repl);
                });
                return P(mallocBytesZ(areCharacters ? utf8Encoder.encode(result) : latin1Bytes(result)));
            }
            catch (e) { regexError(e); return P(0); }
        },
        // a RegExp's handle to its compiled program (the library's regexp_program*): none here, as the patterns are
        // JavaScript's own, so the library gives the source and flags to the functions above
        regexp_program: (expr, flags) => P(0),
        regexp_free: (cm) => { matches.delete(N(cm)); },
        regexp_free_string: (p) => free(p),

        // http (http.cpp): fails with an error code, as a request that could not connect
        http_request: () => { const h = nextResponse++; responses.set(h, {}); return P(h); },
        http_response_success: () => 0,
        http_response_error_code: () => 12029,
        http_response_status: () => 0,
        http_response_headers_length: () => P(0),
        http_response_headers_copy_to: () => { },
        http_response_body_length: () => P(0),
        http_response_body_copy_to: () => { },
        http_response_free: (r) => { responses.delete(N(r)); },

        // process and fs (os.cpp)
        tslang_os_result_length: () => resultBytes.length,
        tslang_os_result_copy_to: (buffer, count) => { if (N(buffer) && count > 0) u8().set(resultBytes.subarray(0, count), N(buffer)); },
        tslang_os_entry: (i) => (i < 0 || i >= entries.length ? -1 : setResult(entries[i])),
        tslang_process_argc: () => args.length,
        tslang_process_argv: (i) => (i < 0 || i >= args.length ? -1 : setResult(args[i])),
        tslang_process_getenv: (name) => { const v = node?.process.env[readStr(name)]; return v === undefined ? -1 : setResult(v); },
        // a name that is empty or has an '=' is EINVAL, as the C++ wrappers say it (setenv's own error)
        tslang_process_setenv: (name, value) =>
        {
            if (!validEnvName(readStr(name))) return invalidEnvName("setenv", readStr(name));
            if (node) node.process.env[readStr(name)] = readStr(value);
            return 0;
        },
        tslang_process_unsetenv: (name) =>
        {
            if (!validEnvName(readStr(name))) return invalidEnvName("unsetenv", readStr(name));
            if (node) delete node.process.env[readStr(name)];
            return 0;
        },
        tslang_process_env_count: () => { entries = node ? Object.entries(node.process.env).map(([k, v]) => `${k}=${v}`) : []; return entries.length; },
        tslang_process_cwd: () => setResult(node ? node.process.cwd() : "/"),
        tslang_process_chdir: (path) => { needNode("process.chdir"); try { node.process.chdir(readStr(path)); return 0; } catch (e) { return fsFail(e, "chdir", readStr(path)); } },
        tslang_process_pid: () => (node ? node.process.pid : 1),
        tslang_process_platform: () => setResult(node ? node.process.platform : "browser"),
        // (os.homedir asks the variable itself: this is the system's word, for when there is none)
        tslang_os_homedir: () => { try { return setResult(node ? node.os.userInfo().homedir : "/"); } catch (e) { return fsFail(e, "uv_os_homedir", ""); } },
        tslang_os_hostname: () => setResult(node ? node.os.hostname() : "localhost"),
        // process.untilStopped (the library's wrappers/stop.cpp), which every wait asks: Ctrl+C ends Node here, and nothing
        // else asks the program to stop, so no wait is ended. 1, or 0 within another one
        tslang_stop_begin: (fail) => (stopDepth++ === 0 ? 1 : 0),
        tslang_stop_end: () => { stopDepth--; return 0; },
        tslang_stop_end_wait: () => {},
        tslang_stop_pending: () => 0,
        tslang_stop_watched: () => 0,
        tslang_stop_requested: () => 0,
        tslang_stop_request: () => {},
        // console.time and console.count (the library's wrappers/console.cpp). A thread has a host of its own here, so labels are
        // each thread's own, not the program's
        tslang_console_timer_start: (name, now) =>
        {
            const label = readStr(name);
            if (consoleTimers.has(label)) return 0;
            consoleTimers.set(label, now);
            return 1;
        },
        tslang_console_timer: (name, end) =>
        {
            const label = readStr(name);
            const start = consoleTimers.get(label);
            if (start === undefined) return -1;
            if (end) consoleTimers.delete(label);
            return start;
        },
        tslang_console_count: (name) =>
        {
            const label = readStr(name);
            const count = (consoleCounts.get(label) ?? 0) + 1;
            consoleCounts.set(label, count);
            return count;
        },
        tslang_console_count_reset: (name) => (consoleCounts.delete(readStr(name)) ? 1 : 0),

        // the terminal (the library's wrappers/console.cpp): a program run here has none, so only FORCE_COLOR gives it styles
        tslang_console_is_terminal: () => 0,
        tslang_console_columns: () => 0,
        tslang_console_clear: () => {},
        tslang_console_style: (style) =>
        {
            const force = node?.process.env.FORCE_COLOR;
            if (!force || force === "0") return 0;
            const styles = { bold: 122, dim: 222, italic: 323, underline: 424, inverse: 727, red: 3139, green: 3239, yellow: 3339,
                             blue: 3439, magenta: 3539, cyan: 3639, white: 3739, gray: 9039 };
            return styles[readStr(style)] ?? 0;
        },
        tslang_console_read_hidden: () => readLine(),
        tslang_process_exit: (code) => { throw new ExitSignal(code); },
        tslang_fs_read_file: (path) =>
        {
            needNode("fs");
            try { return setResult(new Uint8Array(node.fs.readFileSync(readStr(path)))); }
            catch (e) { return fsFail(e, e.code === "EISDIR" ? "read" : "open", readStr(path)); }
        },
        tslang_fs_write_file: (path, bytes, count, append) =>
        {
            needNode("fs");
            try { (append ? node.fs.appendFileSync : node.fs.writeFileSync)(readStr(path), bytesOf(N(bytes), Math.max(0, count))); return 0; }
            catch (e) { return fsFail(e, "open", readStr(path)); }
        },
        tslang_fs_stat: (path, sizePtr, mtimePtr) =>
        {
            needNode("fs");
            try
            {
                const st = node.fs.statSync(readStr(path));
                dv().setFloat64(N(sizePtr), st.size, true);
                dv().setFloat64(N(mtimePtr), Math.floor(st.mtimeMs), true);
                return st.isFile() ? 1 : st.isDirectory() ? 2 : 3;
            }
            catch (e) { return fsFail(e, "stat", readStr(path)); }
        },
        tslang_fs_read_dir: (path) =>
        {
            needNode("fs");
            try { entries = node.fs.readdirSync(readStr(path)).sort(); return entries.length; }
            catch (e) { entries = []; return fsFail(e, "scandir", readStr(path)); }
        },
        tslang_fs_mkdir: (path, recursive) => { needNode("fs"); try { node.fs.mkdirSync(readStr(path), { recursive: !!recursive }); return 0; } catch (e) { return fsFail(e, "mkdir", readStr(path)); } },
        tslang_fs_mkdtemp: (prefix) => { needNode("fs"); try { return setResult(node.fs.mkdtempSync(readStr(prefix))); } catch (e) { return fsFail(e, "mkdtemp", readStr(prefix) + "XXXXXX"); } },
        tslang_fs_remove: (path, recursive, force) => { needNode("fs"); try { node.fs.rmSync(readStr(path), { recursive: !!recursive, force: !!force }); return 0; } catch (e) { return fsFail(e, "rm", readStr(path)); } },
        tslang_fs_rmdir: (path) => { needNode("fs"); try { node.fs.rmdirSync(readStr(path)); return 0; } catch (e) { return fsFail(e, "rmdir", readStr(path)); } },
        tslang_fs_rename: (from, to) => { needNode("fs"); try { node.fs.renameSync(readStr(from), readStr(to)); return 0; } catch (e) { return fsFail(e, "rename", readStr(from), readStr(to)); } },
        tslang_fs_copy_file: (from, to) => { needNode("fs"); try { node.fs.copyFileSync(readStr(from), readStr(to)); return 0; } catch (e) { return fsFail(e, "copyfile", readStr(from), readStr(to)); } },

        // the library's wrappers/file.cpp
        tslang_file_open: (path, flags) =>
        {
            needNode("fs");
            const f = { fd: -1, path: readStr(path), position: 0, seekable: true, kept: new Uint8Array(0), text: new Uint8Array(0) };
            files.set(++lastFile, f);
            const text = readStr(flags);
            const parsed = /^(?:(r)(\+?)|([wa])(\+?)|([wa])x(\+?)|([wa])\+x)$/.exec(text);
            if (!parsed) { fileFail(f, "EINVAL", `open as '${text}'`); return P(lastFile); }
            const exclusive = text.includes("x");
            const plus = text.includes("+");
            f.readable = plus || text[0] === "r";
            f.writable = plus || text[0] !== "r";
            f.append = text[0] === "a";
            try
            {
                if (!exclusive && node.fs.statSync(f.path, { throwIfNoEntry: false })?.isDirectory()) fileFail(f, "EISDIR", "open");
                else
                {
                    f.fd = node.fs.openSync(f.path, text[0] + (exclusive ? "x" : "") + (plus ? "+" : ""));
                    f.seekable = node.fs.fstatSync(f.fd).isFile();
                }
            }
            catch (e) { fileFail(f, e, "open"); }
            return P(lastFile);
        },
        tslang_file_is_open: (handle) => (fileOf(handle).fd >= 0 ? 1 : 0),
        tslang_file_read: onFile("read", (f, bytes, count, given, at) =>
        {
            if (!f.readable) return fileFail(f, "EBADF", "read");
            if (given && !(f.seekable && isFilePosition(at))) return fileFail(f, f.seekable ? "EINVAL" : "ESPIPE", "read");
            // (what a line read from a pipe left)
            const kept = given ? f.kept.subarray(0, 0) : f.kept.subarray(0, count);
            if (!given) f.kept = f.kept.subarray(kept.length);
            const got = readFile(f, count - kept.length, given ? at : f.position);
            u8().set(kept, N(bytes));
            u8().set(got, N(bytes) + kept.length);
            const done = kept.length + got.length;
            if (!given) f.position += done;
            return done;
        }),
        tslang_file_write: onFile("write", (f, bytes, count, given, at) =>
        {
            if (!f.writable) return fileFail(f, "EBADF", "write");
            if (given && !(f.seekable && !f.append && isFilePosition(at))) return fileFail(f, f.seekable ? "EINVAL" : "ESPIPE", "write");
            const data = bytesOf(N(bytes), count);
            const start = given ? at : f.position;
            for (let done = 0; done < count;)
            {
                done += node.fs.writeSync(f.fd, data, done, count - done, f.seekable && !f.append ? start + done : null);
            }
            if (!given && !f.append) f.position += count;
            return 0;
        }),
        tslang_file_read_line: onFile("read", (f) =>
        {
            if (!f.readable) return fileFail(f, "EBADF", "read");
            const parts = [];
            let taken = 0;
            let ended = false;
            while (!ended)
            {
                const fromKept = f.kept.length > 0;
                let part = fromKept ? f.kept : new Uint8Array(65536);
                if (!fromKept)
                {
                    let got = 0;
                    try { got = node.fs.readSync(f.fd, part, 0, part.length, f.seekable ? f.position + taken : null); }
                    catch (e) { if (e.code !== "EOF") throw e; }
                    part = part.subarray(0, got);
                }
                if (part.length === 0) break;
                const end = part.indexOf(10);
                ended = end >= 0;
                const used = ended ? end + 1 : part.length;
                // (a file is read again from where the line ends)
                f.kept = f.seekable ? part.subarray(0, 0) : part.subarray(used);
                parts.push(part.subarray(0, ended ? end : used));
                taken += used;
            }
            f.position += taken;
            if (taken === 0) { fileText(f, ""); return -1; }
            const line = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
            parts.reduce((at, part) => { line.set(part, at); return at + part.length; }, 0);
            return fileText(f, ended && line[line.length - 1] === 13 ? line.subarray(0, line.length - 1) : line);
        }),
        tslang_file_position: (handle) => fileOf(handle).position,
        tslang_file_set_position: onFile("seek", (f, at) =>
        {
            if (!f.seekable || !isFilePosition(at)) return fileFail(f, f.seekable ? "EINVAL" : "ESPIPE", "seek");
            f.position = at;
            return 0;
        }),
        tslang_file_size: onFile("fstat", (f) => (f.seekable ? node.fs.fstatSync(f.fd).size : 0)),
        tslang_file_truncate: onFile("ftruncate", (f, length) =>
        {
            if (!f.writable) return fileFail(f, "EBADF", "ftruncate");
            if (!f.seekable || !isFilePosition(length)) return fileFail(f, "EINVAL", "ftruncate");
            try { node.fs.ftruncateSync(f.fd, length); }
            // (Windows: one opened to append can't be cut through its handle)
            catch (e) { if (e.code !== "EPERM" || !f.append) throw e; node.fs.truncateSync(f.path, length); }
            return 0;
        }),
        tslang_file_sync: onFile("fsync", (f) => { if (f.writable && f.seekable) node.fs.fsyncSync(f.fd); return 0; }),
        tslang_file_close: onFile("close", (f) => { const fd = f.fd; f.fd = -1; node.fs.closeSync(fd); return 0; }),
        tslang_file_text_length: (handle) => fileOf(handle).text.length,
        tslang_file_text_copy_to: (handle, target, count) => { u8().set(fileOf(handle).text.subarray(0, count), N(target)); },
        tslang_file_free: (handle) => { files.delete(N(handle)); },

        // the library's wrappers/crypto.cpp: the state is the program's, an array of 240 bytes, so a hash never
        // finished leaves nothing here. The data's hash at 0, an HMAC's outer one at 108, and at 216 whether it is one.
        // `keyLength` is -1 for a plain hash
        tslang_sha256_start: (state, key, keyLength) =>
        {
            state = N(state);
            const block = new Uint8Array(64);
            if (keyLength > 64)
            {
                const shorter = new Uint8Array(108);
                sha256.start(shorter);
                sha256.add(shorter, u8().subarray(N(key), N(key) + keyLength));
                block.set(sha256.finish(shorter));
            }
            else if (keyLength > 0)
            {
                block.set(u8().subarray(N(key), N(key) + keyLength));
            }

            const all = u8().subarray(state, state + 240).fill(0);
            sha256.start(all.subarray(0, 108));
            if (keyLength >= 0)
            {
                sha256.add(all.subarray(0, 108), block.map((b) => b ^ 0x36));
                sha256.start(all.subarray(108, 216));
                sha256.add(all.subarray(108, 216), block.map((b) => b ^ 0x5c));
                all[216] = 1;
            }
        },
        tslang_sha256_update: (state, data, count) => sha256.add(u8().subarray(N(state), N(state) + 108), u8().subarray(N(data), N(data) + count)),
        tslang_sha256_finish: (state, digest) =>
        {
            const all = u8().subarray(N(state), N(state) + 240);
            let result = sha256.finish(all.subarray(0, 108));
            if (all[216])
            {
                sha256.add(all.subarray(108, 216), result);
                result = sha256.finish(all.subarray(108, 216));
            }

            u8().set(result, N(digest));
            all.fill(0);
        },
        // (getRandomValues gives at most 65536 bytes a call, and takes no shared memory)
        tslang_random_bytes: (buffer, count) =>
        {
            for (let at = 0; at < count; at += 65536)
            {
                u8().set(globalThis.crypto.getRandomValues(new Uint8Array(Math.min(65536, count - at))), N(buffer) + at);
            }

            return 0;
        },
        tslang_equal_bytes: (a, b, count) =>
        {
            const x = u8().subarray(N(a), N(a) + count), y = u8().subarray(N(b), N(b) + count);
            let difference = 0;
            for (let i = 0; i < count; i++) difference |= x[i] ^ y[i];
            return difference === 0 ? 1 : 0;
        },
    };

    // an import nobody wrote: a clear error when the program calls it, not a failed instantiation
    const imports = {
        env: new Proxy(env, {
            get: (target, name) =>
                name in target ? target[name] : (...a) => { throw new Error(`the wasm host has no import env.${String(name)}`); },
            has: () => true,
        }),
    };

    const attach = (inst) =>
    {
        instance = inst;
        memory = inst.exports.memory ?? env.memory;
        is64 = typeof inst.exports.__heap_base?.value === "bigint";
    };

    const run = (inst) =>
    {
        attach(inst);
        initHeap();

        try
        {
            inst.exports.__wasm_call_ctors?.();
            let code;
            const main = inst.exports.__main_void ?? inst.exports.__original_main;
            if (main)
            {
                code = main();
            }
            else if (inst.exports.main.length >= 2)
            {
                // main(argc, argv): C's char **, its strings in the module's memory
                const ptrSize = is64 ? 8 : 4;
                const argv = malloc((args.length + 1) * ptrSize);
                args.forEach((arg, i) =>
                {
                    const p = mallocBytesZ(utf8Encoder.encode(arg));
                    if (is64) dv().setBigUint64(argv + i * ptrSize, BigInt(p), true); else dv().setUint32(argv + i * ptrSize, p, true);
                });
                if (is64) dv().setBigUint64(argv + args.length * ptrSize, 0n, true); else dv().setUint32(argv + args.length * ptrSize, 0, true);
                code = inst.exports.main(args.length, P(argv));
            }
            else
            {
                code = inst.exports.main();
            }

            // async tasks nothing awaited still run, as the native runtime's threads would run them
            while (asyncTasks.length) runAsyncTask();

            return typeof code === "number" ? code : (typeof code === "bigint" ? Number(code) : 0);
        }
        catch (e)
        {
            if (e instanceof ExitSignal) return e.code;
            if (cppExceptionTag && e instanceof WebAssembly.Exception && e.is(cppExceptionTag)) throw new UncaughtThrow(N(e.getArg(cppExceptionTag, 0)));
            throw e;
        }
    };

    // A thread, in its worker (thread.mjs): the module's function `entry` called with `arg` on a stack
    // and thread-local storage of its own, the program's heap found where run() made it. Whatever
    // ends it, the thread's control block says so, and join() wakes: [0] done, [1] how it ended
    // (THREAD_*), [2] the exit code.
    const runThread = (inst, { entry, arg, control, stackTop, tls }) =>
    {
        attach(inst);
        findHeap();
        const i32 = new Int32Array(buffer(), control, 3);
        let ended = THREAD_RETURNED, code = 0;
        try
        {
            inst.exports.__stack_pointer.value = P(stackTop);
            if (tls) inst.exports.__wasm_init_tls(P(tls));
            functionAt(entry)(P(arg));
            while (asyncTasks.length) runAsyncTask();
        }
        catch (e)
        {
            if (e instanceof ExitSignal)
            {
                ended = THREAD_EXITED;
                code = e.code;
            }
            else
            {
                ended = THREAD_FAILED;
                const uncaught = cppExceptionTag && e instanceof WebAssembly.Exception && e.is(cppExceptionTag);
                write(2, uncaught ? "Uncaught exception (on a thread)\n" : `${e?.stack ?? e}\n`);
            }
        }
        finally
        {
            // what the thread printed is out before join returns
            flush();
            i32[1] = ended;
            i32[2] = code;
            Atomics.store(i32, 0, 1);
            Atomics.notify(i32, 0);
        }
    };

    // Instantiates a module (its bytes, or compiled) with these imports. The C++ exception tag it
    // imports is made here, its parameter a pointer: an i32, or an i64 in a memory64 module. A
    // module that imports its memory starts threads: the memory is shared, made here for the
    // program, or given (`memory`) for a thread's worker.
    const instantiate = async (bytesOrModule, given = {}) =>
    {
        const isModule = bytesOrModule instanceof WebAssembly.Module;
        const memoryType = isModule ? given.memoryType : memoryOf(bytesOrModule);
        compiledModule = isModule ? bytesOrModule : await WebAssembly.compile(bytesOrModule);
        cppExceptionTag = new WebAssembly.Tag({ parameters: [memoryType.is64 ? "i64" : "i32"] });
        env.__cpp_exception = cppExceptionTag;
        moduleMemoryType = memoryType;
        if (memoryType.imported)
        {
            sharedMemory = memoryType.shared;
            const pages = (n) => (memoryType.is64 ? BigInt(n) : n);
            env.memory = given.memory ?? new WebAssembly.Memory({
                initial: pages(memoryType.initial), maximum: pages(memoryType.maximum), shared: memoryType.shared,
                ...(memoryType.is64 ? { address: "i64" } : {}),
            });
        }

        return await WebAssembly.instantiate(compiledModule, imports);
    };

    return { imports, run, runThread, instantiate, env };
}
