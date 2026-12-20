// A primitive given for its wrapper class is a new object of the class holding it, as `new Boolean(true)` is (#1996):
// `function f(): Boolean { return true; }` crashed the compiler (an invalid cast of the i1 to a pointer),
// `const n: Number = 1.5` made an object of the number's bits, and `true` given for a `string | Boolean` failed the
// module's verification. The wiki's `Symbol.toPrimitive` example returned such a union.

function yes(): Boolean {
    return true;
}

function half(): Number {
    return 1.5;
}

function pick(k: number): string | Boolean {
    if (k) return "text";
    return true;
}

const object1 = {
    [Symbol.toPrimitive](hint: string): string | number | Boolean {
        if (hint === "number") {
            return 10;
        }
        if (hint === "string") {
            return "hello";
        }
        return true;
    }
};

function main() {
    assert(yes().valueOf() === true, "a boolean returned as Boolean");
    assert(half().toFixed(2) == "1.50", "a number returned as Number");

    const n: Number = 2.5;
    assert(n.valueOf() + 1 == 3.5, "a number declared as Number");

    const b: Boolean = false;
    assert(b.valueOf() === false, "a boolean declared as Boolean");

    const t = pick(0);
    assert(t instanceof Boolean, "a boolean given for string | Boolean is the class's object");
    assert(typeof pick(1) == "string", "the string stays a string");

    assert(+object1 == 10, "toPrimitive's number");
    assert(`${object1}` == "hello", "toPrimitive's string");

    print("done.");
}
