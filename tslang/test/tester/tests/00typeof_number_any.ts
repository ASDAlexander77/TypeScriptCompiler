// #1553: `typeof x === "number"` is true of an any or an unknown holding an integer, as in JavaScript. `typeof x` itself still
// names the type the value is held as
function kind(x: unknown): string {
    if (typeof x === "number") return "number";
    if (typeof x === "string") return "string";
    if (typeof x === "boolean") return "boolean";
    return "other";
}

function byCase(x: any): string {
    switch (typeof x) {
        case "string": return "s";
        case "number": return "n";
        case "boolean": return "b";
        default: return "?";
    }
}

function twice(x: any): number {
    if (typeof x !== "number") return -1;
    return x * 2;
}

function half<T>(x: T): number {
    return typeof x === "number" ? <number>x / 2 : 0;
}

function main() {
    const i: any = 5;
    const f: any = 2.5;
    const s: any = "t";
    assert(typeof i === "number" && "number" == typeof i && !(typeof i !== "number"), "an integer");
    assert(typeof f === "number" && typeof s !== "number" && typeof s === "string", "a fraction, a string");
    assert(typeof i == "s32" && typeof f == "number", "the names are as they were");

    assert(kind(1) == "number" && kind(1.5) == "number" && kind("x") == "string" && kind(true) == "boolean", "an unknown");
    assert(kind(null) == "other" && kind(undefined) == "other", "null and undefined");
    assert(byCase(7) == "n" && byCase(7.5) == "n" && byCase("x") == "s" && byCase(false) == "b" && byCase(null) == "?", "a switch");

    assert(twice(21) == 42 && twice(1.25) == 2.5 && twice("x") == -1, "narrowed to a number");
    assert(half(5) == 2.5 && half("x") == 0, "a type parameter");

    let total = 0.5;
    let text = "";
    for (const v of [1, "a", 2, "b"]) {
        if (typeof v === "number") total += v;
        else text += v;
    }

    assert(total == 3.5 && text == "ab", "a union's integer");

    const n = 3;
    assert(typeof n === "number" && typeof "abc"[0] === "string", "known when it is compiled");
    print("done.");
}
