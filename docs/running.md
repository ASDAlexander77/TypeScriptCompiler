# Running and compiling programs

- [Example](#example)
- [Run as JIT](#run-as-jit) ([JIT cache](#jit-cache))
- [Debugging JIT code with GDB (Linux)](#debugging-jit-code-with-gdb-linux)
- [Compile as Binary Executable](#compile-as-binary-executable)

Other targets: [Android](android.md), [WebAssembly](wasm.md).

## Example

```typescript
abstract class Department {
    constructor(public name: string) {}

    printName(): void {
        print("Department name: " + this.name);
    }

    abstract printMeeting(): void; // must be implemented in derived classes
}

class AccountingDepartment extends Department {
    constructor() {
        super("Accounting and Auditing"); // constructors in derived classes must call super()
    }

    printMeeting(): void {
        print("The Accounting Department meets each Monday at 10am.");
    }

    generateReports(): void {
        print("Generating accounting reports...");
    }
}

function main() {
    let department: Department; // ok to create a reference to an abstract type
    department = new AccountingDepartment(); // ok to create and assign a non-abstract subclass
    department.printName();
    department.printMeeting();
    //department.generateReports(); // error: department is not of type AccountingDepartment, cannot access generateReports
}
```

Run

```bat
tslang --emit=jit --opt --shared-libs=TypeScriptRuntime.dll example.ts
```

Result

```text
Department name: Accounting and Auditing
The Accounting Department meets each Monday at 10am.
```

## Run as JIT

File ``hello.ts``

```typescript
function main() {
    print("Hello World!");
}
```

Build

```bat
tslang hello.ts
```

Result

```text
Hello World!
```

### JIT cache

The JIT compiles the program and each `.ts` module it imports into an object file of its own and
keeps it in a `__jit` folder next to the source file. On the next run it loads those objects
instead of compiling the files again, as long as nothing they were compiled from has changed: the
file itself, the files it references, what the modules it imports declare, `lib.d.ts`, the
options, or the `tslang` build. An edited module is recompiled; the files that import it are
recompiled only when what it declares changed (a signature, a class's fields or methods, an enum),
not for a change inside a body, an initializer or a default value.

A file that is recompiled while the modules it imports are in the cache reads those modules from
what their objects export (a `.d.ts` beside each object) instead of compiling their sources again, so an edit to the
program's own file does not run every body of every module it imports. Which modules are read that
way is decided before anything is compiled, so the same cache always gives the same objects.
`TSLANG_JIT_NO_DECLS=1` turns this off.

```text
hello.ts
__jit/hello.ts.<hash>.o        the object
__jit/hello.ts.<hash>.o.deps   what it was compiled from
__jit/hello.ts.<hash>.d.ts     what it exports, read by the files importing it
```

The files that have to be compiled are compiled at the same time, one thread each, the biggest
first. On a first run the imports are read from the files' texts, so every file starts at once; a
program whose imports form a cycle compiles its own file first, and the rest start after it.

- `--jit-cache-dir=<folder>` keeps all the objects in one folder instead;
- `--jit-jobs=<n>` compiles at most `n` files at the same time (default: the number of hardware
  threads; `--jit-jobs=1` compiles them one after another). A project sets it in its
  `tsconfig.json` as `"tslang": { "jit-jobs": 16 }`. Past some count more threads only compete for
  memory: a 24-core machine compiled golden_line fastest at 16;
- `--jit-cache=false` turns the cache off: everything is compiled into one module on every run.

A program whose imports form a cycle is compiled into one object. Its modules can't be compiled
one by one, which is also true for `--emit=obj`.

## Project file (tsconfig.json)

The options and the file to compile can live in `tsconfig.json`, beside `compilerOptions`, in a
section of tslang's own. tsc and VS Code ignore it, as tslang ignores what is tsc's.

```jsonc
{
    "extends": "./base.json",
    "compilerOptions": { "strict": true, "outDir": "out" },
    "files": ["main.ts"],
    "tslang": {
        "emit": "exe",
        "mm": "rc",
        "opt": true,
        "lib": ["mylib.lib"]
    }
}
```

```bat
tslang -p .
tslang -p path\to\tsconfig.json
tslang
```

- `-p` (or `--project`) takes the file or its folder. With no `-p` and no input file, tslang reads
  `./tsconfig.json` when that names a file to compile; otherwise it reads the program from stdin as
  before. With an input file and no `-p`, no project file is read.
- The keys of `tslang` are the command-line options without dashes (`"mm": "rc"`,
  `"opt_level": 2`, `"di": true`). A list option takes an array. A key that is not an option is an
  error.
- The file to compile is `tslang.entry`, else the only name in `files`, else the only `.ts` named
  in `include` (no wildcards). An input file on the command line wins over all of them. tslang
  compiles that file and what it imports, not a set of files.
- Of `compilerOptions`, tslang reads `strictNullChecks` (or `strict`), `outFile` (as `-o`),
  `outDir` (the default output name in that folder), and `jsx`, `jsxFactory` and
  `jsxFragmentFactory` (as `--jsx`, `--jsx-factory`, `--jsx-fragment-factory`: [JSX](jsx.md)). The rest are tsc's and ignored, `noEmit`
  among them, since the `tsconfig.json` that `tslang --new` writes sets it for the editor.
- An option given on the command line wins over the file, for a list too (the two are not merged).
  An option in `tslang` wins over the `compilerOptions` one that means the same.
- `extends` takes a path (or an array of them, a later one winning), relative to the file that
  names it. A package name (`"@tsconfig/node20"`) is an error: tslang does not look in
  `node_modules`.
- Relative paths are relative to the file that names them: the entry, `files`, `outDir`, `-o`,
  the `*-lib-path` options, `jit-cache-dir`, `obj`, `own-facts`, and `lib` or `shared-libs` when
  that file is there (otherwise it is a name the linker looks up).
- The file may hold comments and trailing commas.
- `--verbose` prints which project file was read.
- `tslang --new <name>` writes a `tslang` section with the entry file and the library paths, so
  `tslang` in the new folder runs the project and `tslang --emit=exe` builds it. A `--cmake`
  project gets none: CMake passes the options there.

## Options in a file's comments

A comment at the top of a file, before its first statement, sets an option for that file. It wins over the command line and
the `tsconfig.json`:

```typescript
// @strict-null false
// @check-reads true
```

| Comment | Option | What it covers |
|---|---|---|
| `// @strict-null true` or `false` | `--strict-null-checks` | the file and what is compiled with it; read only from the file being compiled, not from one it references |
| `// @check-reads true` or `false` | [`--check-reads`](#checking-array-reads---check-reads) | the array reads written in this file |

- `@check-reads` is each file's own: a program can check all its files but the one with its hot loops, or only one of them.
  A file that says nothing is compiled as the option says, whatever the file importing it says. A generic function or class
  is checked as the file it is written in says, not the one that uses it.
- `// @check-reads` alone means `true`; a value other than `true` or `false` is an error.
- The comment is for the whole file: one further down is not read, so a part of a file cannot be switched.

## Checking a file without building it

`tslang --emit=check file.ts` reports the errors and warnings a build of the file would, and
writes nothing: the file is compiled and its MLIR lowered as far as the LLVM dialect, which is
where the last of them are found (those of `-mm=own`'s ownership passes among them), and no code
is made. It exits with 0 when there is no error. Give it the options the build has (`-mm=own`,
`--strict-null-checks`, a `tsconfig.json`), since its errors depend on them. It checks the file
given; a module it imports is read for its declarations and checked when it is given itself.
`--emit=mlir` stops before the ownership passes and misses their errors.

Each message is `file:line:column: error: text` (or `warning:`), the form the VS Code projects
`tslang --new` writes match in their build tasks, and an editor can run it on save.

The VS Code extension in [`editors/vscode`](../editors/vscode/README.md) runs it while you type,
on the file's unsaved text (`tslang --emit=check -` reads the program from stdin), with the options
of the nearest `tsconfig.json`, and shows the messages in the editor and the Problems panel.

## Debugging JIT code with GDB (Linux)

JIT-compiled TypeScript can be debugged at source level with GDB — breakpoints on `.ts` lines,
stepping, and backtraces all work. The JIT registers every compiled object with the debugger via
the standard [GDB JIT interface](https://sourceware.org/gdb/current/onlinedocs/gdb.html/JIT-Interface.html),
so an attached GDB picks up the DWARF debug info at runtime.

Two things are required:

- pass `--di` so the compiler emits debug information;
- run **without** `--opt` (JIT debug registration is only enabled when optimizations are off).

```bash
gdb --args tslang --di hello.ts
(gdb) break hello.ts:2
Make breakpoint pending on future shared library load? (y or [n]) y
(gdb) run
```

The breakpoint stays *pending* until the JIT compiles and registers your code, then binds and stops
with full source context:

```text
Thread 1 "tslang" hit Breakpoint 1, main () at hello.ts:2
2           print("Hello World!");
```

From there the usual GDB commands work on the JIT'd frames: `next`, `step`, `info locals`, `bt`.

Notes:

- The `(No debugging symbols found in tslang)` warning at startup refers to the compiler binary
  itself and is harmless — the debug info for *your* code arrives when the JIT registers it.
- The `debugger;` TypeScript statement is also supported: it compiles to a debug trap instruction,
  so execution stops exactly there when a debugger is attached. Without a debugger attached it
  terminates the process with `SIGTRAP`, so remove it when you are done.
- For LLDB, enable its JIT loader first: `settings set plugin.jit-loader.gdb enable`.

## Compile as Binary Executable

> Make sure you have download `tslang` from releases first.

The compile process may use a few environment variables so the linker can find the
runtime libraries, then invoke `tslang` with `--emit=exe`. **Edit the paths to match your
checkout** — the `C:\dev\...` / `~/dev/...` values are only examples.

| Variable | Points to |
| --- | --- |
| `GC_LIB_PATH` | Boehm GC library (the garbage collector) |
| `LLVM_LIB_PATH` | Not needed any more: programs no longer link an LLVM library. Still accepted so older scripts keep working |
| `TSLANG_LIB_PATH` | TSLANG runtime library |
| `DEFAULT_LIB_PATH` | Default library |

### Compile on Windows

Build

```bat
tslang --emit=exe hello.ts
```

Run

```text
hello.exe
```

Result

```text
Hello World!
```

### Compile on Linux (Ubuntu 20.04 and 22.04)

Build

```bash
./tslang --emit=exe hello.ts --relocation-model=pic
```

Run

```text
./hello
```

Result

```text
Hello World!
```

`--verbose` prints the linker's command line. It cannot be run again by hand: the objects tslang made for the build are
temporary, and are gone once it is done. Those given with `--obj` stay, and so do the others for an Apple target with
`--di`.

### Programs of several modules

A program that imports `.ts` modules is built from its main file alone: `tslang --emit=exe main.ts`
compiles each module it imports - directly or through another - into an object of its own and
links them with it (`--emit=dll` too, and the library then declares what those modules export).
A module given already as an object (`tslang --emit=obj lib.ts`, then `--obj=lib.obj`) is not
linked again: an object named after the module, or whose declarations beside it (`lib.d.ts`, written
by `--emit=obj`) are the module's, stands for it. Modules that import each other
build too, unless one of them has code at its top level, which none of them can be compiled
without - as with `--emit=obj`.

`--emit=exe` compiles the modules at the same time, `--jobs=<n>` of them at most (default: the number of hardware
threads; `--jobs=1` compiles them one after another). The program and the messages do not depend on it, with one
exception: an error that ends the compiler itself (`LLVM ERROR: ...`, or a crash) may come before the error of an
earlier module, or from a file the program turns out not to have. `--jobs=1` then shows the first error. A project sets
it in its `tsconfig.json` as `"tslang": { "jobs": 8 }`; `--jobs` on the command line wins. More jobs take more memory:
`--jobs` limits that.

Some builds compile one module after another whatever `--jobs` says: `-mm=own`, `--obj`, a program from stdin, modules
that import each other, `--split-dwarf-output`, and the options of LLVM and MLIR that print or count across modules
(`--mlir-print-ir-after-all`, `--print-after-all`, `--mlir-timing`, `--time-passes`, `--stats`, `--debug` and others of
those names), and any build with `TSLANG_GPU_DUMP` set. So a dump or a timing reads the same as before; `--jobs=1` is not needed for it.

### Linking it yourself

An object from `tslang --emit=obj --entry-point` can be linked by another tool (CMake, `link.exe`) with
TypeScriptDefaultLib and TypeScriptAsyncRuntime. An exception nothing catches is reported by
TypeScriptAsyncRuntime (`error: uncaught exception: ...` and its stack, exit code 1). On Windows the
object that defines `main` asks the linker for that reporter itself. On Linux, pass
`-Wl,-u,__tslang_report_uncaught` to the link, as tslang's own link does; without it such a program
ends with no message.

### Checking array reads (`--check-reads`)

An array element read past the array's end, or at a negative index, is not checked by default: it gives what the
memory there holds, or crashes, where JavaScript gives `undefined`. With `--check-reads` it throws a `RangeError`, under
`--emit=jit` and in an executable, in every memory model:

```typescript
function main() {
    const a = [1, 2, 3];
    try {
        print(a[3]);
    } catch (e) {
        if (e instanceof RangeError) print(e.message); // Invalid array index: element 3 read of an array of 3
    }
}
```

- An element the program asks about is `undefined` outside the array, as in JavaScript: `a[i] ?? d`, `a[i]?.x`, `a[i]?.()` and
  `rows[y]?.[x]`. A test of another form (`if (a[i])`, `a[i] === undefined`) reads it first and throws.
- `a[i] += v`, `a[i]++` and `a[i] ??= v` read the element first and are checked. `a[i] = v` past the end grows the array, as before.
- Checked is the code compiled with the option, the default library's generic functions compiled into the program
  among it; the library's already compiled code is not. A typed array's read is not changed: outside it is 0.
- `// @check-reads true` or `// @check-reads false` at the top of a file switches it for that file's reads, whatever the option
  is: see [Options in a file's comments](#options-in-a-files-comments).
- With `--no-default-lib`, which has no `RangeError`, the check stops the program with a message.
- A `@kernel` run on the GPU has the GPU's own check ([gpu.md](gpu.md)).

A program that relies on `a[a.length]` being `undefined` throws with it. What it costs is in
[performance.md](performance.md).

### AddressSanitizer (Linux)

`--sanitize=address` instruments the program with AddressSanitizer and links its runtime. A use after free, a double
free, or an out-of-bounds read or write of the heap, the stack or a global stops the program with a report that says
where it happened and where the block was allocated and freed:

```bash
./tslang --emit=exe --sanitize=address -mm=rc hello.ts
./hello
```

- Linux executables only (`--emit=exe`); the JIT runs inside tslang, which has no sanitizer runtime.
- The runtime (`libclang_rt.asan.a`) comes from the clang resource directory (`lib/clang/<version>`) of an LLVM with
  compiler-rt, such as the official LLVM release package: `--clang-resource-dir`, `TSLANG_CLANG_RESOURCE_DIR`, the
  LLVM tslang was built with, or `lib/clang/<version>` beside tslang.
- Under -mm=rc and -mm=own every object is the C library's `malloc`, which the sanitizer watches, and LeakSanitizer
  reports what is never freed. Under -mm=gc the collector's heap is its own: only what the program allocates with
  `malloc` is watched, and leak checking is off (it would take blocks only the collector's objects point at for
  leaks).
- mimalloc, the heap an executable uses otherwise, is left out: the sanitizer's `malloc` is the one that watches.
