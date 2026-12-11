// wasm objects have the tail-call feature (Wasm 3.0): a call the optimizer marks `tail`, right before its
// function's return, is a return_call (see test-compile-wasm-tail-call). Elsewhere it is an ordinary program.
declare function rand(): int;

function nextRandom(): int {
    return rand();
}

function main() {
    const r = nextRandom();
    assert(r >= 0);
    print("done.");
}
