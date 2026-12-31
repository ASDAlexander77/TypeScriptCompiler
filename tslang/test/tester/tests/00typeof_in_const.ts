// `const kind = typeof v`: compared as `typeof v` is (#2889: it was compared with the name of the type, "s32", and
// `kind === "number"` was false for a number), as often as asked (#2887: in a generic function the second comparison read a freed
// value, and the compiler crashed)
function twice<T>(v: T): string {
    const kind = typeof v;
    if (kind == "string") return "s";
    if (kind == "number") return "n";
    if (kind == "boolean") return "b";
    return "o";
}

function fields<T extends object>(values: T): string {
    let all = "";
    for (const k in values) {
        const kind = typeof values[k];
        if (kind == "number") all += k + ":n ";
        else if (kind == "string") all += k + ":s ";
        else all += k + ":o ";
    }

    return all;
}

function named(v: any): string {
    const kind = typeof v;
    switch (kind) {
    case "number": return "N";
    case "string": return "S";
    case "boolean": return "B";
    default: return "D";
    }
}

function captured(v: any): boolean {
    const kind = typeof v;
    const f = () => kind === "number";
    return f() && "number" === kind && !(kind !== "number");
}

function same(a: any, b: any): boolean {
    const ka = typeof a, kb = typeof b;
    return ka === kb && ka === typeof b;
}

const five = 5;
const kindOfFive = typeof five;

function main() {
    assert(twice("x") == "s" && twice(1) == "n" && twice(2.5) == "n" && twice(true) == "b" && twice({ a: 1 }) == "o", "in a generic function");
    assert(fields({ port: 1, name: "x", on: true }) == "port:n name:s on:o ", "in a loop over the fields");
    assert(named(1) == "N" && named(1.5) == "N" && named("x") == "S" && named(false) == "B" && named(null) == "D", "in a switch");
    assert(captured(1) && captured(0.5) && !captured("x"), "in a closure");
    assert(same(1, 2.5) && same("a", "b") && !same(1, "a"), "two of them");
    assert(kindOfFive == "number" && !(kindOfFive == "string") && kindOfFive === "number", "of the file");
    const n: number | string = twice(1) == "n" ? "text" : 1;
    const kindOfUnion = typeof n;
    assert(kindOfUnion == "string" && kindOfUnion != "number", "of a union");
    print("done.");
}
main();
