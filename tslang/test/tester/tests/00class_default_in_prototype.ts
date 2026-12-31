// A generic class named with its default by a generic function whose parameter is a `T` too: `Box` is a Box<u8>, not of
// the function's T (#2870)
class Arr<T> {
    a: T[];
    constructor(x: T[]) {
        this.a = x;
    }

    count(): number {
        return this.__count();
    }

    private __count(): number {
        return this.a.length;
    }
}

class Box<T = u8> {
    constructor(private s: string) {}

    size(): number {
        return this.s.length;
    }

    bytes(): Arr<u8> {
        return new Arr<u8>([1, 2]);
    }
}

class Pair<A, B = A> {
    constructor(public a: A, public b: B) {}
}

function sizeOf<T = u8>(box: Box): number {
    return box.size() + box.bytes().count();
}

function serve<T = u8>(handler: (url: string) => Box): number {
    return handler("/x").size();
}

function made<T>(handler: () => Box, t: T): T {
    return handler().size() == 5 ? t : t;
}

function both<A>(p: Pair<number>, a: A): number {
    return p.a + p.b;
}

class Q<T> {
    constructor(public t: T) {}

    size(b: Box): number {
        return b.size();
    }
}

function main() {
    assert(sizeOf(new Box("hello")) == 7);
    assert(serve((url: string): Box => new Box("hello " + url)) == 8);
    assert(serve((url) => new Box(url)) == 2);
    assert(made(() => new Box("hello"), 6) == 6);
    assert(made(() => new Box("hello"), "a") == "a");
    assert(both(new Pair<number>(3, 4), "x") == 7);
    assert(new Q("t").size(new Box("four")) == 4);
    print("done.");
}
