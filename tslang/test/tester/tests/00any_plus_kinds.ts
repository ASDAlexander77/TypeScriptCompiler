// `+` of an `any` and a boolean: a number beside a number, text beside text (#2661). A boolean counted as neither, and the
// sum was one of texts, or a crash.

function main() {
    const o: any = { s: "t", n: 2, b: true };

    assert(o.s + 5 == "t5", "text + number");
    assert(o.n + 5 == 7, "number + number");
    assert(5 + o.s == "5t", "number + text");
    assert(o.s + true == "ttrue", "text + true");
    assert(true + o.s == "truet", "true + text");
    assert(o.n + true == 3, "number + true");
    assert(o.n + false == 2, "number + false");
    assert(true + o.n == 3, "true + number");
    assert(o.b + 1 == 2, "true in any + number");
    assert(o.b + o.n == 3, "any + any");

    let q: number = o.n + 1;
    q *= 2;
    assert(q == 6, "a number after it");

    print("done.");
}
