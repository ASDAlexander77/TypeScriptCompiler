// GitHub #1144 item 3b: for wasm32-pc-emscripten, `puts` (which print calls) and the default library's `time` were
// declared returning nothing; the C library's return int and time_t, and wasm-ld made each mismatched call a trap
// ("unreachable" before main: the Math static constructor calls time). They are declared with their C results.
// Linked with em++ it prints "hello from emscripten time ok" and exits 5.
@nodrops declare function time(destTime: Reference<long>);

function main(): int {
    let t: long = 0;
    time(ReferenceOf(t));
    print("hello from emscripten", t > 0 ? "time ok" : "time 0");
    return 5;
}
