# tslang for VS Code

Shows tslang's own errors and warnings in the editor while you type: integer literals that are
`s32`, strict nullability, `-mm=own` ownership errors, and anything else a build would report.
It runs `tslang --emit=check -` on the open file's text (unsaved edits included). That reads the
file, reports what a build would, and writes nothing.

VS Code's own TypeScript checking keeps running beside it. tslang's messages are marked
`tslang(N)` in the Problems panel, VS Code's own `ts(N)`: N is the message's number, listed in
[docs/diagnostic-codes.md](../../docs/diagnostic-codes.md). A parser message keeps tsc's number
(`tslang(1005)` is tsc's TS1005). A message with no number (a compiler that predates the numbers,
or one of MLIR's own) is marked `tslang`.

## Install

The extension has no dependencies and needs no build step. Either:

- copy (or link) this folder to `%USERPROFILE%\.vscode\extensions\tslang` (on Linux and macOS,
  `~/.vscode/extensions/tslang`) and restart VS Code, or
- make a `.vsix` with `npx @vscode/vsce package` in this folder, then run
  **Extensions: Install from VSIX...**.

Then tell it where the compiler is, if `tslang` is not on `PATH`:

```json
"tslang.path": "C:\\tslang\\bin\\tslang.exe",
"tslang.env": { "DEFAULT_LIB_PATH": "C:\\tslang\\defaultlib" }
```

## What it checks

- Each `.ts` / `.tsx` file is checked on its own, from its own folder, so `./` imports resolve
  as they do in a build. An imported file's errors show when that file is open.
- The options in the nearest `tsconfig.json` above the file are read, as `tslang -p` reads
  them: its `"tslang"` section (`"mm": "own"`) and `strict`. `tslang.args` adds options; they
  win over the file's.
- A note the compiler attaches ("it may be released or overwritten here") shows as related
  information under its error.

## Settings

| Setting | Default | |
|---|---|---|
| `tslang.enable` | `true` | check TypeScript files with tslang |
| `tslang.path` | `tslang` | the compiler: a full path or a name on `PATH` |
| `tslang.args` | `[]` | more options, such as `["-mm=own"]` |
| `tslang.env` | `{}` | environment variables for the compiler, such as `DEFAULT_LIB_PATH` |
| `tslang.checkOn` | `type` | `type`: after a pause in typing; `save`: when the file is saved |
| `tslang.delay` | `500` | milliseconds after the last keystroke before a check |
| `tslang.useProjectFile` | `true` | read the nearest `tsconfig.json` |
| `tslang.timeout` | `30000` | milliseconds a check may take before it is stopped |

Commands: **tslang: Check This File** and **tslang: Show Output** (the command line, exit code and
time of each check, and the compiler's output when it stopped without a message it could place).

## Tests

```
node test/parse.test.js
node test/extension.smoke.js <path to tslang.exe>
```

The second runs the extension against a real compiler with a stand-in for the VS Code API. Set
`DEFAULT_LIB_PATH` for it as for any tslang run.
