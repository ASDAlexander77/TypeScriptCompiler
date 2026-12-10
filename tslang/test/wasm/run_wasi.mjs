// Runs a standalone wasm32-pc-emscripten program - tslang --emit=exe -mtriple=wasm32-pc-emscripten - under
// Node's WASI. Such a program imports only wasi_snapshot_preview1: Emscripten's own C and C++ libraries and
// the default library built for Emscripten (its scripts/build_emscripten.*) are linked into it, so it needs
// no host of its own (compare host.mjs, wasm32-unknown-unknown's).
//
//   node run_wasi.mjs program.wasm [args...]
//
// The exit code is the program's own, or 1 for a trap or an uncaught exception.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { WASI } from "node:wasi";
import { writeAllSync } from "./host.mjs";

const file = process.argv[2];
if (!file)
{
    console.error("usage: node run_wasi.mjs program.wasm [args...]");
    process.exit(2);
}

// WASI writes the program's output straight to the descriptors it is given. A pipe Node made non-blocking
// (stdout under run_tests.mjs and CI) refuses a write while it is full, and the output is lost (00stack_test's
// two million lines stopped short on Linux CI): into a pipe, the output goes to files first, copied out at the
// end through writeAllSync, which waits for the pipe to drain.
const piped = !process.stdout.isTTY;
const outputs = piped ? fs.mkdtempSync(path.join(os.tmpdir(), "run_wasi-")) : null;
const outFile = piped ? path.join(outputs, "stdout") : null;
const errFile = piped ? path.join(outputs, "stderr") : null;
const stdout = piped ? fs.openSync(outFile, "w") : 1;
const stderr = piped ? fs.openSync(errFile, "w") : 2;

const wasi = new WASI({ version: "preview1", args: [file, ...process.argv.slice(3)], env: process.env, returnOnExit: true,
                        stdout, stderr });
try
{
    const { instance } = await WebAssembly.instantiate(fs.readFileSync(file), wasi.getImportObject());
    process.exitCode = wasi.start(instance);
}
catch (e)
{
    console.error(e instanceof WebAssembly.Exception ? "Uncaught exception" : (e?.stack ?? String(e)));
    process.exitCode = 1;
}

if (piped)
{
    fs.closeSync(stdout);
    fs.closeSync(stderr);
    writeAllSync(fs, 1, fs.readFileSync(outFile));
    writeAllSync(fs, 2, fs.readFileSync(errFile));
    fs.rmSync(outputs, { recursive: true, force: true });
}
