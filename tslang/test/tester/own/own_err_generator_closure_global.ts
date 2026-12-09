// -mm=own rejects: the closure reads `text`, a variable of the generator, which is a field of the generator object
// that the closure borrows. Kept in a global, it could be called after the generator is gone (USER RULING 12-09:
// such a closure stays in its generator). The same program runs under gc, and under rc and none while the generator
// is alive.
let kept: () => number = () => 0;

function* g(code: number) {
    let text = "abc" + code;
    kept = () => text.length;
    yield 1;
}

function main() {
    for (const v of g(7)) {
        print(kept());
    }

    print("done.");
}
