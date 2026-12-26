// A float of another width than number's - f32, f16, f64 - has the members a number has: the default library
// declares them on `number`, as an integer has them (#2540: "Can't resolve property 'toFixed' of type f32", and
// in a function with a for...of over strings a second error about the iterator's length). Values as Node gives
// them for the same numbers.
function label(x: f32): string {
    let s = "";
    for (const u of ["a", "b"]) s += u;
    return s + x.toFixed(1);
}

class Reading {
    constructor(public value: f32) {}
    text(): string { return this.value.toFixed(2); }
}

function main() {
    const a: f32 = 1.5;
    assert((a as number).toFixed(2) == "1.50", "as number");
    assert(a.toFixed(2) == "1.50", "f32 toFixed");
    assert(a.toString() == "1.5", "f32 toString");
    assert(a.toPrecision(3) == "1.50", "f32 toPrecision");
    assert(a.toExponential(1) == "1.5e+0", "f32 toExponential");

    const d: f64 = 2.25;
    assert(d.toFixed(1) == "2.3", "f64 toFixed");
    assert(d.toString() == "2.25", "f64 toString");

    const h: f16 = 0.5;
    assert(h.toFixed(3) == "0.500", "f16 toFixed");

    const xs: f32[] = [1.25, 2.5];
    assert(xs[1].toFixed(2) == "2.50", "element");
    assert(xs.map(v => v.toFixed(1)).join(",") == "1.3,2.5", "in a callback");

    const t = new Float32Array(2);
    t[0] = 3.75;
    assert(t[0].toFixed(1) == "3.8", "typed array element");

    assert(new Reading(0.25).text() == "0.25", "field");
    assert(label(a) == "ab1.5", "with a for...of over strings");
    assert((a + a).toFixed(0) == "3", "expression");

    print("done.");
}
