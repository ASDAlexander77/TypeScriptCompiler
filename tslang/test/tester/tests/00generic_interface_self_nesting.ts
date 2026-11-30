// A generic interface whose fields name a deeper instantiation of itself: `I<T[]>` (it went past the depth limit) and
// `Foo<Foo<T>>` (its name tripled at each level). Each is made when something uses it (both were TS2589).
interface IObservable<T> {
    v: T;
    n?: IObservable<T[]>;
}

interface Foo<T> {
    x?: Foo<Foo<T>>;
    value: T;
}

class Leaf<T> {
    constructor(public value: T) {}
    x?: Foo<Foo<T>>;
}

function valueOf(f: Foo<number>) {
    return f.value;
}

function main() {
    // never made in full past the first
    const f: Foo<number> = { value: 5 };
    assert(valueOf(f) == 5);
    assert(f.x === undefined);

    // a class given to the interface
    const leaf = new Leaf<number>(7);
    assert(valueOf(leaf) == 7);

    // six levels, each made where it is read
    const o: IObservable<number> = { v: 1, n: { v: [2], n: { v: [[3]], n: { v: [[[4]]], n: { v: [[[[5]]]], n: { v: [[[[[6]]]]] } } } } } };
    assert(o.n.v[0] == 2);
    assert(o.n.n.n.n.n.v[0][0][0][0][0] == 6);

    print("done.");
}
