// Values of type `unknown` and `any`: instanceof (#1708), `catch (e: unknown)` (#1709), `as number[]` (#1710)

class Vec {
    constructor(readonly x: number) {
    }

    equals(o: unknown) {
        return o instanceof Vec && o.x === this.x;
    }
}

class Failure {
    constructor(public text: string) {
    }
}

function textOf(e: unknown) {
    if (e instanceof Failure) return e.text;
    if (typeof e === "string") return "'" + e + "'";
    return "?";
}

assert(new Vec(3).equals(new Vec(3)), "the same");
assert(!new Vec(3).equals(new Vec(4)), "another");
assert(!new Vec(3).equals("3"), "a string");
assert(!new Vec(3).equals(new Failure("3")), "another class");

function caught(kind: number) {
    try {
        if (kind == 0) throw new Failure("f");
        if (kind == 1) throw "s";
        throw 5;
    } catch (e: unknown) {
        return textOf(e);
    }
}

assert(caught(0) == "f", "a class thrown");
assert(caught(1) == "'s'", "a string thrown");
assert(caught(2) == "?", "a number thrown");

const ints: any = [1, 2];
assert((ints as number[])[1] == 2, "integers");
const halves: any = [1.5, 2];
assert((halves as number[])[0] == 1.5, "numbers");
const nothing: any = [];
assert((nothing as number[]).length == 0, "none");
print("done.");
