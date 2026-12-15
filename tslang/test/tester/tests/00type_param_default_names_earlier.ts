// A type parameter's default may name the type parameters before it (`<T = number, R = Resp<T>>`): it is read with those
// known. It was read in the caller's context alone ("can't find type by name: T"), and an explicit argument with nothing to
// infer from (`make<number>()`) was not zipped before the defaults after it (tsc's destructureOfVariableSameAsShorthand.ts)

interface Resp<T = number> {
    data: T;
}

function make<T = number, R = Resp<T>>(): R {
    const r: Resp<T> = { data: <T><unknown>5 };
    return <R><unknown>r;
}

function wrapIt<T, R = Resp<T>>(v: T): R {
    const r: Resp<T> = { data: v };
    return <R><unknown>r;
}

function pair<A, B = A[]>(a: A, b?: B): B | undefined {
    return b;
}

function pick<T, K extends keyof T = keyof T>(o: T, k: K): T[K] {
    return o[k];
}

class Box<T = string, B = Resp<T>> {
    constructor(public held: B) {}
}

function main() {
    // defaults only
    const a = make();
    assert(a.data == 5, "make()");

    // an explicit argument and nothing to infer from
    const b = make<number>();
    assert(b.data == 5, "make<number>()");

    // inferred, and explicit, through the call's operands
    const c = wrapIt(7);
    assert(c.data == 7, "wrapIt(7)");
    const d = wrapIt<string>("x");
    assert(d.data == "x", "wrapIt<string>");
    const e = pair<number>(1, [2, 3]);
    assert(e!.length == 2, "pair<number>");

    assert(pick({ x: 42 }, "x") == 42, "pick");

    const box = new Box<number>({ data: 9 });
    assert(box.held.data == 9, "Box<number>");

    print("done.");
}
