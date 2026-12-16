// #1559: in an instance of a generic function, the branches of `typeof` tests no member of a union can pass are not made,
// and an object of the union is the object where the test says "tuple" or "object" (JSON.stringify of `[1, { d: "x" }]`)
function keys<T>(v: T): string {
    let r = "";
    for (const k in v) r += k;
    return r;
}

function kind<T>(value: T): string {
    if (typeof value == "string") {
        return "s";
    } else if (typeof value == "array") {
        let r = "";
        for (const e of value) r += kind(e);
        return "[" + r + "]";
    } else if (typeof value == "class") {
        return "c";
    } else if (typeof value == "tuple") {
        return "{" + keys(value) + "}";
    } else if (typeof value == "object") {
        return "{" + keys(value) + "}";
    } else {
        return "n";
    }
}

function main() {
    const mixed = [1, { d: 2.5 }];
    assert(kind(mixed[0]) == "n" && kind(mixed[1]) == "{d}", "a number or an object");
    let all = "";
    for (const m of mixed) all += kind(m);
    assert(all == "n{d}", "each");
    assert(kind([1, 2]) == "[nn]" && kind("x") == "s", "one type");
    print("done.");
}
