// An `any` plus a number: text when the any holds text, a sum when it holds a number (#2117, it was NaN)
function plus(z: any) { return z + 1; }

function main() {
    const x: any = "a";
    let y: any = "b";
    assert(x + 1 == "a1", "a const any and a number");
    assert(1 + x == "1a", "a number and an any");
    assert(y + 1.5 == "b1.5", "an any and a fraction");
    y = 2;
    assert(y + 1 == 3, "an any holding a number");
    assert(1.5 + y == 3.5, "a fraction and an any holding a number");
    assert("" + plus("q") == "q1", "through a parameter");
    assert(plus(1) == 2, "a number through a parameter");
    print("done.");
}
