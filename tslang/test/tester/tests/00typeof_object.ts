// `typeof x === "object"` is true of an array, a class's instance, an interface and null too, as in JavaScript (#1629)
class Cat {
    lives = 9;
}

interface Named {
    name: string;
}

function isObject(x: any) {
    return typeof x === "object";
}

function livesOf(x: Cat | string) {
    if (typeof x === "object") {
        return x.lives;
    }

    return x.length;
}

function total(x: number[] | number) {
    return typeof x === "object" ? x.length : x;
}

function kindOf(x: { kind: "a", n: number } | { kind: "b", s: string } | null) {
    return typeof x === "object" && x !== null ? x.kind : "none";
}

function nameOf(x: any): string {
    switch (typeof x) {
        case "object": return x === null ? "null" : "object";
        case "number": return "number";
        default: return "other";
    }
}

function narrow(x: readonly number[] | number): readonly number[] {
    if (x instanceof Array) {
        return x;
    }

    return [x];
}

function main() {
    const named: Named = { name: "n" };
    assert(typeof new Cat() === "object" && typeof named === "object" && typeof [1] === "object" && typeof null === "object");
    assert(typeof main !== "object" && typeof 1 !== "object");
    assert(isObject(new Cat()) && isObject([1]) && isObject(null) && isObject({ a: 1 }) && isObject({ a: { b: 1 } }));
    assert(!isObject(1) && !isObject("s") && !isObject(undefined) && !isObject(true));
    assert(livesOf(new Cat()) == 9 && livesOf("abc") == 3);
    assert(total([1, 2]) == 2 && total(7) == 7);
    assert(kindOf({ kind: "b", s: "q" }) == "b" && kindOf(null) == "none");
    assert(nameOf({ a: 1 }) == "object" && nameOf(null) == "null" && nameOf(1) == "number" && nameOf("s") == "other");
    assert(narrow([4])[0] == 4 && narrow(5)[0] == 5);
    print("done.");
}
