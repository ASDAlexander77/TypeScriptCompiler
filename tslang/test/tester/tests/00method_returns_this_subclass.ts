// A method of a base class that returns `this` - written `: this`, or every `return` giving `this` - called on an object
// of a subclass gives that object as of the subclass, as TypeScript's `this` type has it: a builder chain goes on with
// the subclass's methods (#1969).
class Builder {
    total = 0;
    add(n: number) {
        this.total += n;
        return this;
    }
    reset(): this {
        this.total = 0;
        return this;
    }
}

class Doubling extends Builder {
    twice(n: number) {
        return this.add(n).add(n);
    }
    half() {
        return this.total / 2;
    }
}

class Deeper extends Doubling {
    tag() {
        return "deep";
    }
}

function main() {
    assert(new Doubling().add(1).twice(2).total == 5, "a chain on the subclass");
    const d = new Deeper();
    assert(d.reset().add(4).twice(1).half() == 3, "the written `: this` and the inferred one");
    assert(d.add(1).tag() == "deep", "two classes down");
    const b: Builder = d;
    assert(b.add(1).total == 8, "through the base class: of the base class");
    print("done.");
}
