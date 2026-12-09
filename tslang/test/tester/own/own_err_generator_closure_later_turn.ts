// -mm=own rejects: the closure is kept in a variable of the generator, which is fine, and read out of it on a later
// turn into a global - where it could be called after the generator is gone.
let kept: () => number = () => 0;

function* g(code: number) {
    let text = "abc" + code;
    const read = () => text.length;
    yield read();
    kept = read;
    yield 2;
}

function main() {
    for (const v of g(7)) {
        print(v, kept());
    }

    print("done.");
}
