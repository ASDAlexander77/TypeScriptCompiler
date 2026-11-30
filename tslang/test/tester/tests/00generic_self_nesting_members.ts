// A generic class whose fields and method signatures name a deeper instantiation of itself: laying out Box<number>
// needs only a reference to Box<Box<number>>, which is made in full when something uses it (TS2589 before).
class Box<T> {
    constructor(public v: T) {}
    inner?: Box<Box<T>>;
    // a signature naming the deeper one; the body does not read its members
    same(other: Box<Box<T>>): Box<Box<T>> {
        return other;
    }
}

class Wrap<T> {
    constructor(public d: T[]) {}
    nested?: Wrap<T[]>;
}

class Pair<K, V> {
    constructor(public k: K, public v: V) {}
    swapped?: Pair<V, Pair<K, V>>;
}

function main() {
    // never made in full: Box<Box<number>> is a type only
    const one = new Box<number>(1);
    assert(one.v == 1);
    assert(one.inner === undefined);

    // made in full by its use here
    const two = new Box<number>(2);
    two.inner = new Box<Box<number>>(new Box<number>(20));
    assert(two.inner.v.v == 20);
    assert(two.same(two.inner).v.v == 20);

    // three levels, each made where it is used
    const deep = new Box<Box<number>>(new Box<number>(3));
    deep.inner = new Box<Box<Box<number>>>(new Box<Box<number>>(new Box<number>(30)));
    assert(deep.inner.v.v.v == 30);

    const w = new Wrap<number>([1, 2]);
    w.nested = new Wrap<number[]>([[3, 4]]);
    assert(w.nested.d[0][1] == 4);

    const p = new Pair<string, number>("a", 1);
    assert(p.k == "a" && p.swapped === undefined);

    print("done.");
}
