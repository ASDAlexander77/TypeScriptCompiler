// -mm=own rejects: the closure reads `text`, a variable of the generator, and is given to a method that keeps it -
// it could be called after the generator is gone. Given to a function that only calls it, it is accepted
// (00catch_variable_closure_generator.ts).
class Keeper {
    f: () => number = () => 0;
    keep(f: () => number) { this.f = f; }
}

function* g(k: Keeper, code: number) {
    let text = "abc" + code;
    k.keep(() => text.length);
    yield 1;
}

function main() {
    const k = new Keeper();
    for (const v of g(k, 7)) {
        print(k.f());
    }

    print("done.");
}
