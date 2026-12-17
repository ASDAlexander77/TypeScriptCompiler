// generic classes as they are written every day
// a static method's type parameter named as the class's (#1754)
class Box<T> {
    constructor(public v: T) {
    }

    static of<T>(v: T) {
        return new Box<T>(v);
    }

    // a callback that returns the same generic class (#1759)
    flatMap<U>(f: (v: T) => Box<U>): Box<U> {
        return f(this.v);
    }
}

// a private constructor, called by the class's own static method (#1760: it was not called, with nothing said)
class Maybe<T> {
    private constructor(private readonly v: T) {
    }

    static of<A>(v: A) {
        return new Maybe<A>(v);
    }

    get(): T {
        return this.v;
    }
}

class Base<T> {
    protected constructor(readonly v: T) {
    }
}

class Derived extends Base<string> {
    constructor() {
        super("k");
    }
}

// a private field read in an arrow of a method whose parameter has the field's name (#1752)
function each(xs: number[], f: (x: number) => void) {
    for (const x of xs) {
        f(x);
    }
}

class Points {
    private ps: number[] = [];

    use(ps: number[]) {
        each(ps, p => {
            this.ps.push(p);
        });
        return this.ps.length;
    }
}

function main() {
    assert(Box.of(3).v == 3 && Box.of<string>("a").v == "a", "its own T");
    assert(new Box<number>(8).flatMap(x => new Box<string>("a" + x)).v == "a8", "flatMap");
    assert(Maybe.of(8).get() == 8 && Maybe.of("x").get() == "x", "private constructor");
    assert(new Derived().v == "k", "protected constructor");
    assert(new Points().use([1, 2]) == 2, "private field in an arrow");
    print("done.");
}
