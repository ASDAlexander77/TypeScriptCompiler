// Runs a standalone wasm32-pc-emscripten program - tslang --emit=exe -mtriple=wasm32-pc-emscripten - under
// Node's WASI. Such a program imports only wasi_snapshot_preview1: Emscripten's own C and C++ libraries and
// the default library built for Emscripten (its scripts/build_emscripten.*) are linked into it, so it needs
// no host of its own (compare host.mjs, wasm32-unknown-unknown's).
//
//   node run_wasi.mjs program.wasm [args...]
//
// The exit code is the program's own, or 1 for a trap or an uncaught exception.
import fs from "node:fs";
import process from "node:process";
import { WASI } from "node:wasi";

const file = process.argv[2];
if (!file)
{
    console.error("usage: node run_wasi.mjs program.wasm [args...]");
    process.exit(2);
}

const wasi = new WASI({ version: "preview1", args: [file, ...process.argv.slice(3)], env: process.env, returnOnExit: true });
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
