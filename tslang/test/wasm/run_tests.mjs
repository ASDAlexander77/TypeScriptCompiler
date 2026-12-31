// Compiles tests for wasm and runs each under Node with the JavaScript host (host.mjs).
//
//   node run_tests.mjs [options] [filter]
//
//   --suite=tester,defaultlib,error-adapters  which tests (default: all)
//                                tester      the tester's tests (tslang/test/tester/tests), as
//                                            test-runner builds them: --no-default-lib. A test passes
//                                            when its program exits with 0 and prints "done.".
//                                defaultlib  the default library's tests (TypeScriptCompilerDefaultLib/tests),
//                                            linked with the wasm default library, as its tests.ps1 runs
//                                            them: a test passes when it prints "ALL DONE", writes
//                                            nothing to stderr and exits with 0.
//                                error-adapters  a program that throws, linked with the wasm default library: it has to
//                                            take the keys adapter of Error from the library (--default-lib-adapters).
//                                            wasm-ld makes a symbol nothing defines an import, so the program links
//                                            and runs without it: none of its imports may be an adapter. Not under
//                                            own, which makes no adapters.
//   --triple=wasm32,wasm64     targets (default: both). `emscripten` too, not by default: wasm32-pc-emscripten,
//                              linked by tslang itself into a standalone program (Emscripten's sysroot and the
//                              default library's scripts/build_emscripten.* build) and run under Node's WASI
//                              (run_wasi.mjs). Needs --emsdk-sysroot or EMSDK.
//                              `emscripten-pthread`, not by default either: wasm32-pc-emscripten compiled to an
//                              object and linked by `em++ -pthread` into a JavaScript program with threads
//                              (Thread.spawn, Worker) and Node's file system (-sNODERAWFS), run as `node x.js`.
//                              Needs EMSDK (or em++ on PATH).
//   --emsdk-sysroot=<dir>      Emscripten's sysroot (default: $EMSDK/upstream/emscripten/cache/sysroot)
//   --mm=none,rc,own           memory models (default: all three; gc has no wasm build)
//   --debug                    --di --opt_level=0 programs and the debug default library (default: --opt)
//   --tslang=<path>            tslang (default: the release build tree, else tslang on PATH)
//   --default-lib-repo=<dir>   the default library's repository (default: ../TypeScriptCompilerDefaultLib
//                              next to this one); its __build holds the wasm default library
//   -j<n>                      tests at a time (default: the number of CPUs)
//   --out=<dir>                where the .wasm files and results.txt go (default: ./out)
//   --timeout=<seconds>        per program run (default: 60)
//   --host-tests               only the tests that go through the JavaScript host (hostTests below): what
//                              a pull request runs on wasm32
//   --require-run              a test compiled but not run (wasm64 before Node 24) fails (CI)
//   filter                     a regular expression the test's file name has to match
//
// The tester's tests are the single-file ones its CMakeLists.txt runs (`test-compile-*`): the others
// in the folder are multi-file tests, tests that expect a compile error, or not run at all.
//
// Skipped, and listed as such: the default library's tests marked "// gc only", "// linux only",
// "// websocket server" or (under own) "// not own", and the tests in wasm_skips.txt, each with its reason.
//
// Under -mm=own, a test that does not compile for wasm is compiled once more for the host
// (--emit=obj): if that fails too, the failure is not wasm's - what -mm=own cannot prove yet - and it
// is listed apart (NATIVE), not counted as a failure. ctest runs only a few tests under own natively;
// it runs the whole corpus under none and rc, so there a wasm compile error is always a failure.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { repo, makeSuites, loadSkips, skipReason, runProcess, lastLines, firstLines, report, runJobs } from "../suites.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));

const options = {
    suite: ["tester", "defaultlib", "error-adapters"], triple: ["wasm32", "wasm64"], mm: ["none", "rc", "own"], debug: false,
    jobs: os.cpus().length, out: path.join(here, "out"), timeout: 60, filter: null,
};
for (const arg of process.argv.slice(2))
{
    let m;
    if ((m = /^--suite=(.+)$/.exec(arg))) options.suite = m[1].split(",");
    else if ((m = /^--triple=(.+)$/.exec(arg))) options.triple = m[1].split(",");
    else if ((m = /^--mm=(.+)$/.exec(arg))) options.mm = m[1].split(",");
    else if (arg === "--debug") options.debug = true;
    else if ((m = /^--tslang=(.+)$/.exec(arg))) options.tslang = m[1];
    else if ((m = /^--emsdk-sysroot=(.+)$/.exec(arg))) options.emsdkSysroot = m[1];
    else if ((m = /^--default-lib-repo=(.+)$/.exec(arg))) options.defaultLibRepo = path.resolve(m[1]);
    else if ((m = /^-j(\d+)$/.exec(arg))) options.jobs = Number(m[1]);
    else if ((m = /^--out=(.+)$/.exec(arg))) options.out = path.resolve(m[1]);
    else if ((m = /^--timeout=(\d+)$/.exec(arg))) options.timeout = Number(m[1]);
    else if (arg === "--require-run") options.requireRun = true;
    else if (arg === "--host-tests") options.hostTests = true;
    else if (!arg.startsWith("-")) options.filter = new RegExp(arg);
    else { console.error(`unknown option ${arg}`); process.exit(2); }
}

// --host-tests: what the programs ask of host.mjs - dates, files, regular expressions, number texts,
// locale, threads, async, exceptions. The rest of the corpus is the compiler's and the library's own
// code: a pull request runs it on wasm64 (this host) and on Emscripten (32-bit pointers), so on wasm32
// only the two together, 32-bit pointers through this host, are left to test.
const hostTests = {
    defaultlib: /^(date_|fs|process|regex|exec_index|match_object|string_(match|normalize|locale|toLocale)|number_|print(Float|Int)|json(_read|_index)?\.|atomics|thread_|worker_|message_queue|shared_array_buffer|sleep|promise|math|temporal_|error_|catch_library|uri|typed_array_float16|finalization|weakref)/,
    tester: /^(00)?(async|await|promise|for_await|top_level_await|try_|catch|throw|main_argc|number_text|print)/,
    "error-adapters": /./,
};

if (options.mm.includes("gc"))
{
    console.error("-mm=gc has no wasm build (the garbage collector is not built for wasm): use none, rc or own");
    process.exit(2);
}

const exe = process.platform === "win32" ? "tslang.exe" : "tslang";
options.tslang ??= [
    path.join(repo, "__build/tslang/windows-msbuild-2026-release/bin", exe),
    path.join(repo, "__build/tslang/ninja/release/bin", exe),
].find((p) => fs.existsSync(p)) ?? exe;
options.defaultLibRepo ??= path.resolve(repo, "../TypeScriptCompilerDefaultLib");
const defaultLibPath = path.join(options.defaultLibRepo, "__build");

for (const triple of options.triple)
{
    if (!["wasm32", "wasm64", "emscripten", "emscripten-pthread"].includes(triple)) { console.error(`unknown triple ${triple}: wasm32, wasm64, emscripten or emscripten-pthread`); process.exit(2); }
}

// em++: Emscripten's own, or the one on PATH. On Windows Emscripten 7 has em++.exe, older ones em++.bat,
// which Node runs only through cmd (as it does a bare name, looked up on PATH).
const emxx = (() =>
{
    const names = process.platform === "win32" ? ["em++.exe", "em++.bat"] : ["em++"];
    const dir = process.env.EMSDK ? path.join(process.env.EMSDK, "upstream/emscripten") : undefined;
    return (dir && names.map((n) => path.join(dir, n)).find((p) => fs.existsSync(p))) ?? "em++";
})();
const runEmxx = (args, options) => process.platform === "win32" && !emxx.endsWith(".exe")
    ? runProcess(process.env.ComSpec ?? "cmd.exe", ["/d", "/c", emxx, ...args], options)
    : runProcess(emxx, args, options);

if (options.triple.includes("emscripten"))
{
    options.emsdkSysroot ??= process.env.EMSDK ? path.join(process.env.EMSDK, "upstream/emscripten/cache/sysroot") : undefined;
    if (!options.emsdkSysroot || !fs.existsSync(options.emsdkSysroot))
    {
        console.error(`emscripten: Emscripten's sysroot not found (${options.emsdkSysroot ?? "set EMSDK or --emsdk-sysroot"})`);
        process.exit(2);
    }
}

const skips = loadSkips(path.join(here, "wasm_skips.txt"), (x) => x.startsWith("wasm") || x.startsWith("emscripten"));
const suites = makeSuites(options.defaultLibRepo);

// The module when its code is made (--print-after) says that the adapter is declared, so taken; without it a program that
// makes its own, and so imports none, would pass.
const keysAdapter = /[.]any_keys_\d+</;
suites["error-adapters"] = {
    dir: path.join(repo, "tslang/test/tester/error-adapters"),
    files: () => ["throw.ts"],
    compileArgs: ["--nowarn", "--default-lib-adapters=auto", "--print-after=pre-isel-intrinsic-lowering"],
    marker: (source, leg) => leg.mm === "own" ? "own makes no keys adapters" : null,
    passed: suites.defaultlib.passed,
    checkBuilt: (compiled, wasm) =>
    {
        const lines = (compiled.stdout + compiled.stderr).split(/\r?\n/).filter((line) => /^(define|declare) /.test(line) && keysAdapter.test(line));
        if (!lines.some((line) => line.startsWith("declare ") && line.includes("<!ts.class<Error,")))
        {
            return "the keys adapter of Error is not taken from the default library";
        }

        const made = lines.find((line) => line.startsWith("define "));
        if (made) return `a keys adapter is made in the program: ${made}`;
        const missing = WebAssembly.Module.imports(new WebAssembly.Module(fs.readFileSync(wasm))).find((i) => keysAdapter.test(i.name));
        return missing ? `the program imports ${missing.module}.${missing.name}: the default library has not got it` : null;
    },
};

// the environment the compiler looks the default library up in, and nothing of the user's own lib paths
const compileEnv = { DEFAULT_LIB_PATH: defaultLibPath, GC_LIB_PATH: "", LLVM_LIB_PATH: "", TSLANG_LIB_PATH: "" };
const buildArgs = options.debug ? ["--di", "--opt_level=0"] : ["--opt"];

const legs = [];
for (const suiteName of options.suite)
{
    if (!suites[suiteName]) { console.error(`unknown suite ${suiteName}: ${Object.keys(suites).join(", ")}`); process.exit(2); }
    for (const triple of options.triple)
    {
        // compiled to an object there (runOneEmscriptenPthread), which makes its own adapters by default: nothing to check
        if (suiteName === "error-adapters" && triple === "emscripten-pthread") continue;
        for (const mm of options.mm)
            legs.push({ suiteName, suite: suites[suiteName], target: triple, triple, mm, linux: false,
                        name: `${suiteName}-${triple}-${mm}${options.debug ? "-debug" : ""}` });
    }
}

const jobs = [];
const results = [];
for (const leg of legs)
{
    const outDir = path.join(options.out, leg.name);
    fs.mkdirSync(outDir, { recursive: true });
    const files = leg.suite.files().filter((f) => (!options.filter || options.filter.test(f))
        && (!options.hostTests || hostTests[leg.suiteName].test(f))).sort();
    for (const file of files)
    {
        const source = fs.readFileSync(path.join(leg.suite.dir, file), "utf8");
        const reason = skipReason(skips, leg.suite, file, source, leg);
        if (reason) { results.push({ leg: leg.name, file, status: "SKIP", detail: reason }); continue; }
        jobs.push({ leg, file, outDir });
    }
}

// wasm64: LLVM gives a wasm64 module 64-bit tables (table64), which V8 runs from Node 24 on; Node 22
// has memory64 behind a flag, but not the tables. Before 24 a wasm64 test is compiled, not run.
const nodeMajor = Number(process.versions.node.split(".")[0]);
const nodeFlags = nodeMajor < 24 ? ["--experimental-wasm-memory64"] : [];
const canRun = (leg) => leg.triple !== "wasm64" || nodeMajor >= 24;
const runnerOf = (leg) => path.join(here, leg.triple === "emscripten" ? "run_wasi.mjs" : "run.mjs");
const targetArgs = (leg) => leg.triple === "emscripten"
    ? ["-mtriple=wasm32-pc-emscripten", `--emsdk-sysroot-path=${options.emsdkSysroot}`]
    : [`-mtriple=${leg.triple}-unknown-unknown`];

// A test that does not compile for wasm under -mm=own: compiled once more for the host, and listed apart
// (NATIVE) when that fails too - see the top of the file
const compileFailure = async ({ leg, file, outDir }, source, detail) =>
{
    if (leg.mm !== "own") return { leg: leg.name, file, status: "COMPILE", detail };

    const obj = path.join(outDir, file.replace(/\.tsx?$/, ".native.o"));
    const native = await runProcess(options.tslang, ["--emit=obj", `-mm=${leg.mm}`, ...buildArgs, ...leg.suite.compileArgs,
        `-o=${obj}`, source], { env: compileEnv, timeout: 300 });
    fs.rmSync(obj, { force: true });
    if (native.code === 0) return { leg: leg.name, file, status: "COMPILE", detail };
    return { leg: leg.name, file, status: "NATIVE", detail: "native: " + firstLines(native.stderr + native.stdout, 4) };
};

// emscripten-pthread: the default library's archive for a leg, where tslang looks it up
const archives = new Map();
const archiveOf = async (leg) =>
{
    if (leg.suite.compileArgs.includes("--no-default-lib")) return null;
    const key = leg.mm;
    if (!archives.has(key))
    {
        const printed = await runProcess(options.tslang, ["--print-default-lib-dir=lib", "-mtriple=wasm32-pc-emscripten",
            ...buildArgs, `-mm=${leg.mm}`], { env: compileEnv, timeout: 60 });
        archives.set(key, path.join(defaultLibPath, printed.stdout.trim(), "libTypeScriptDefaultLib.a"));
    }

    return archives.get(key);
};

// a test run in the library's folder makes its files there, of the same names on every leg (fs.ts, fs_open.ts): one leg at a time
const lastRunOf = new Map();
const runProgram = ({ leg, file }, args, input) =>
{
    const run = () => runProcess(process.execPath, args, { timeout: options.timeout, cwd: leg.suite.cwd, input });
    if (!leg.suite.cwd) return run();
    const mine = (lastRunOf.get(file) ?? Promise.resolve()).then(run, run);
    lastRunOf.set(file, mine);
    return mine;
};

// compiled by tslang to an object, linked by em++ -pthread (a JavaScript program with threads), run under Node
const runOneEmscriptenPthread = async ({ leg, file, outDir }) =>
{
    const source = path.join(leg.suite.dir, file);
    const obj = path.join(outDir, file.replace(/\.tsx?$/, ".o"));
    const js = path.join(outDir, file.replace(/\.tsx?$/, ".js"));
    fs.rmSync(js, { force: true });
    const compiled = await runProcess(options.tslang, ["--emit=obj", "--entry-point", `-mm=${leg.mm}`,
        "-mtriple=wasm32-pc-emscripten", ...buildArgs, ...leg.suite.compileArgs, `-o=${obj}`, source],
        { env: compileEnv, timeout: 300 });
    if (compiled.code !== 0 || !fs.existsSync(obj))
    {
        return compileFailure({ leg, file, outDir }, source, firstLines(compiled.stderr + compiled.stdout, 6));
    }

    // PROXY_TO_PTHREAD: main runs on a thread of its own, so it can block (join, Atomics.wait) while the
    // browser's - here Node's - main thread starts the workers; EXIT_RUNTIME: the exit code is main's
    const archive = await archiveOf(leg);
    const linked = await runEmxx([obj, ...(archive ? [archive] : []), "-pthread", "-fwasm-exceptions",
        "-sPROXY_TO_PTHREAD", "-sEXIT_RUNTIME=1", "-sALLOW_MEMORY_GROWTH", "-sSTACK_SIZE=1048576",
        "-sNODERAWFS=1", "-Wno-pthreads-mem-growth", ...(options.debug ? ["-g"] : ["-O2"]), "-o", js],
        { timeout: 300 });
    fs.rmSync(obj, { force: true });
    if (linked.code !== 0 || !fs.existsSync(js))
    {
        return { leg: leg.name, file, status: "COMPILE", detail: "em++: " + firstLines(linked.stderr + linked.stdout, 6) };
    }

    const stdinFile = source.replace(/\.tsx?$/, ".stdin");
    const input = fs.existsSync(stdinFile) ? fs.readFileSync(stdinFile) : undefined;
    const run = await runProgram({ leg, file }, ["--no-warnings", js], input);
    // a debug link has Emscripten's assertions, one of which reports, at exit, a message from a worker the
    // runtime has just terminated: not the program's output
    run.stderr = run.stderr.replace(/^received "[^"]*" command from terminated worker: \d+\r?\n?/gm, "");
    if (run.timedOut) return { leg: leg.name, file, status: "TIMEOUT", detail: lastLines(run.stdout + run.stderr, 6) };
    const failure = leg.suite.passed(run);
    if (failure) return { leg: leg.name, file, status: "FAIL", detail: `${failure}\n` + lastLines(run.stdout + run.stderr, 8) };
    return { leg: leg.name, file, status: "PASS" };
};

const runOne = async ({ leg, file, outDir }) =>
{
    if (leg.triple === "emscripten-pthread") return runOneEmscriptenPthread({ leg, file, outDir });

    const source = path.join(leg.suite.dir, file);
    const wasm = path.join(outDir, file.replace(/\.ts$/, ".wasm"));
    fs.rmSync(wasm, { force: true });
    const compiled = await runProcess(options.tslang, ["--emit=exe", `-mm=${leg.mm}`, ...targetArgs(leg),
        ...buildArgs, ...leg.suite.compileArgs, `-o=${wasm}`, source], { env: compileEnv, timeout: 300 });
    if (compiled.code !== 0 || !fs.existsSync(wasm))
    {
        return compileFailure({ leg, file, outDir }, source, firstLines(compiled.stderr + compiled.stdout, 6));
    }

    // (before Node 24 a wasm64 module cannot be read either)
    const wrong = canRun(leg) && leg.suite.checkBuilt?.(compiled, wasm);
    if (wrong) return { leg: leg.name, file, status: "FAIL", detail: wrong };

    if (!canRun(leg))
    {
        return { leg: leg.name, file, status: options.requireRun ? "FAIL" : "BUILT",
                 detail: `compiled; not run: ${leg.triple} needs Node 24 or later (this is ${process.version})` };
    }

    const stdinFile = source.replace(/\.ts$/, ".stdin");
    const input = fs.existsSync(stdinFile) ? fs.readFileSync(stdinFile) : undefined;
    const run = await runProgram({ leg, file }, ["--no-warnings", ...nodeFlags, runnerOf(leg), wasm], input);
    if (run.timedOut) return { leg: leg.name, file, status: "TIMEOUT", detail: lastLines(run.stdout + run.stderr, 6) };
    const failure = leg.suite.passed(run);
    if (failure) return { leg: leg.name, file, status: "FAIL", detail: `${failure}\n` + lastLines(run.stdout + run.stderr, 8) };
    return { leg: leg.name, file, status: "PASS" };
};

console.log(`tslang: ${options.tslang}\ndefault lib: ${defaultLibPath}\nlegs: ${legs.map((l) => l.name).join(", ")}; ${jobs.length} runs, ${results.length} skips`);
await runJobs(jobs, options.jobs, runOne, results);
process.exitCode = report(legs.map((l) => l.name), results, options.out);
