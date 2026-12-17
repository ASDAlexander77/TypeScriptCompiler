// A union that may be undefined compared with a union: it crashed the compiler (#1695)

type Value = number | string;

function same(a: Value, b?: Value) {
    return a === b;
}

function differ(a?: Value, b?: Value) {
    return a !== b;
}

function loose(a: Value | undefined, b: Value) {
    return a == b;
}

class Stack {
    items: Value[] = [1, "b"];

    top(): Value | undefined {
        return this.items.length ? this.items[this.items.length - 1] : undefined;
    }
}

assert(same(1, 1) && same("a", "a"), "equal");
assert(!same(1, 2) && !same("a", "b") && !same(1, "1") && !same(1), "not equal");
assert(!differ() && differ(1) && differ(undefined, "a") && differ(1, 2) && !differ("x", "x"), "both may be missing");
assert(loose("a", "a") && !loose(undefined, "a") && !loose(1, 2), "loosely");
const stack = new Stack();
const expected: Value = "b";
assert(stack.top() === expected, "a method's result");
print("done.");
