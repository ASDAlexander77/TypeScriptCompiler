// An `any` holding an object literal whose valueOf gives a number is compared and computed with by it, a method or a
// function property; and `==` of an `any` holding an object (or a class object) and a number asks its valueOf too
// (#1902): it threw "Can't cast from any type", and `==` was false. (The literal's under every model but -mm=own,
// which reads no `any` by its keys.)
class N {
    valueOf() {
        return 7;
    }
}

function main() {
    if (__MEMORY_MODEL__ != "own") {
        const f: any = { valueOf: function () { return 1; } };
        assert(f <= 1 && f + 1 == 2 && f * 3 == 3, "a function property");
        const m: any = { valueOf() { return 2; } };
        assert(!(m <= 1) && m + 1 == 3 && m > 1, "a method");
        const a: any = { valueOf: () => 5 };
        assert(a == 5 && !(a != 5) && a < 10, "an arrow, and ==");
    }

    const n: any = new N();
    assert(n <= 7 && n + 1 == 8 && n == 7, "a class object");

    // what is no object as before
    const xs: any[] = [5, "5", null, undefined, true, 6];
    let equal = "";
    let notOne = "";
    for (const x of xs) {
        equal += x == 5 ? "t" : "f";
        notOne += x != 1 ? "t" : "f";
    }

    assert(equal == "ttffff", "==");
    assert(notOne == "ttttft", "!=");
    print("done.");
}
