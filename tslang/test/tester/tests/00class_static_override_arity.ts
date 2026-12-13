// a static of a subclass with another arity than the base class's static of its name (#1340): the
// vtable slot's thunk took the static's first parameter for `this`, and with a base static of no
// parameters it read one past the end and crashed the compiler. tsc rejects the first pair (TS2417);
// tslang compiles it as it compiles instance overrides of another arity.

class Base {
    static create(): Base {
        return new Base();
    }

    static make(): number {
        return 1;
    }

    static sum(a: number, b: number): number {
        return a + b;
    }

    kind() {
        return "base";
    }
}

class Kind extends Base {
    static create(size: number): Kind {
        return new Kind();
    }

    static make(scale?: number): number {
        return scale === undefined ? 10 : 10 * scale;
    }

    static sum(): number {
        return 100;
    }

    kind() {
        return "kind";
    }
}

function main() {
    assert(Kind.create(1) !== null);
    assert(Kind.create(1).kind() == "kind");
    assert(Base.create().kind() == "base");

    assert(Kind.make() == 10);
    assert(Kind.make(3) == 30);
    assert(Kind.sum() == 100);
    assert(Base.sum(1, 2) == 3);

    // through the class as a value: the base's slot calls the subclass's static
    const cls: typeof Base = Kind;
    assert(cls.make() == 10, "base slot calls make(scale?) with undefined");
    assert(cls.sum(1, 2) == 100, "extra arguments dropped");

    print("done.");
}
