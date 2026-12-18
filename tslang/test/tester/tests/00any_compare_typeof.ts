// two `any` compared: an object is itself only (#1746), and two `typeof`s compare as JavaScript's do (#1747; #1745 crashed)
function equal(a: any, b: any) {
    return a === b;
}

function sameKind(a: any, b: any) {
    return typeof a === typeof b;
}

function bothObjects(a: any, b: any): boolean {
    if (typeof a !== typeof b || b === null) {
        return false;
    }

    return true;
}

function main() {
    assert(!equal({ a: 1 }, { b: 1 }), "other fields");
    assert(!equal({ a: 1 }, { a: 1 }), "the same fields");
    assert(!equal({ a: "x" }, { a: "x" }), "the same text");
    assert(!equal({ a: 1 }, 1) && !equal(1, "1") && !equal({ a: "x" }, "x"), "other kinds");

    const o = { a: 1 };
    const p = { a: 1 };
    assert(equal(o, o) && !equal(o, p), "references");
    const x: any = { a: 1 };
    const y: any = { a: 1 };
    assert(x === x && x !== y && !(x == y), "in variables");
    assert(equal(1, 1) && equal(2, 2.0) && equal("a", "a") && !equal(1, 2), "values");

    assert(sameKind(1, 1.5) && sameKind("a", "b") && sameKind(true, false), "numbers, strings, booleans");
    assert(sameKind(null, { a: 1 }) && sameKind([1], { a: 1 }), "objects");
    assert(!sameKind(1, "a") && !sameKind(undefined, null), "different");
    const n = 1;
    const m = 2.5;
    assert(typeof n === typeof m, "not any");

    assert(bothObjects({ a: 1 }, { b: 1 }) && !bothObjects({ a: 1 }, 1) && !bothObjects({ a: 1 }, null), "narrowing by it");
    print("done.");
}
