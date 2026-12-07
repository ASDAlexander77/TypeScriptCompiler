// GitHub #1144 item 2: for wasm32-pc-emscripten every catch was dropped - no exception model was set, so each
// invoke was lowered to a call and a thrown exception left the program. Emscripten's catches are wasm exception
// handling now, decided by its C++ runtime (libc++abi): the backend's _Unwind_CallPersonality call is what makes
// __cxa_begin_catch's object. Linked with `em++ -fwasm-exceptions` it exits with 753.
class GameError {
    code: number;
    constructor(code: number) {
        this.code = code;
    }
}

function risky(n: number): number {
    if (n > 2) throw new GameError(n);
    return n;
}

function main(): int {
    let e: number = 0;
    try {
        throw new GameError(7);
    } catch (err) {
        if (err instanceof GameError) e = err.code;
    }

    let f: number = 0;
    try {
        risky(5);
    } catch (err) {
        if (err instanceof GameError) f = err.code;
    }

    let g: number = 0;
    try {
        throw 3;
    } catch (n) {
        g = <number>n;
    }

    return e * 100 + f * 10 + g;
}
