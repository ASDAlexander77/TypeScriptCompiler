// a generic's name with no type arguments, as a type, is the generic with its defaults when every type parameter
// has one, as `new Map()` already is (#1211); `m: Map` of the default library is the same (the tests here have none)
class Box<T = number> {
    constructor(public v: T) {}
    get(): T {
        return this.v;
    }
}

interface Pair<A = string, B = number> {
    a: A;
    b: B;
}

function unbox(b: Box) {
    return b.get();
}

function join(p: Pair) {
    return p.a + p.b;
}

function main() {
    assert(unbox(new Box(5)) == 5, "a class");
    assert(join({ a: "x", b: 2 }) == "x2", "an interface");

    // a variable's type
    const b: Box = new Box(7);
    assert(b.v == 7, "a variable");

    print("done.");
}
