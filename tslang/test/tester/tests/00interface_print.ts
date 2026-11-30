// @strict-null false
// An interface value printed, or put into a string: its `toString` when it has one, as a class's is; null as
// null. It crashed at run time, whatever object was behind it. Without a toString, a string made of it is
// "[object Object]" (String()'s form, user ruling 2026-11-30), and print prints its fields, read through it, as an
// object literal's are (a field of its own type again as `[Object]`).
interface Thing {
    n: number;
    name: string;
}

interface Named {
    label: string;
    toString(): string;
}

interface Base {
    a: number;
}

interface Derived extends Base {
    b: string;
}

interface Chain {
    v: number;
    next: Chain;
}

class Ball implements Thing {
    constructor(public n: number, public name: string) {}
}

@value
interface Hit {
    readonly thing: Thing;
    readonly dist: number;
}

function find(d: number): Hit | null {
    if (d < 0) return null;
    return { thing: new Ball(1, "ball"), dist: d };
}

function main() {
    const t: Thing = new Ball(3, "b");
    assert(`${t}` == "[object Object]", "a class seen through an interface");

    const lit: Thing = { n: 4, name: "lit" };
    assert(`${lit}` == "[object Object]", "an object literal seen through an interface");

    const none: Thing = null;
    assert(`${none}` == "null");

    const named: Named = {
        label: "x",
        toString() {
            return "Named(" + this.label + ")";
        }
    };
    assert(`${named}` == "Named(x)", "its toString");

    const base: Base = { a: 1 };
    const derived: Derived = { a: base.a, b: "two" };
    assert(`${derived}` == "[object Object]", "one that extends another");

    const chain: Chain = { v: 1, next: { v: 2, next: null } };
    assert(`${chain}` == "[object Object]");

    assert(`${find(2)}` == "[object Object]", "a @value value holding an interface");
    assert(`${find(-1)}` == "null");

    print(t, lit, named, derived, chain, find(2));
    print("done.");
}
