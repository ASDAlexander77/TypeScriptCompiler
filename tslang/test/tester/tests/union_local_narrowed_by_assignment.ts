// a union local given one of its members is that member from here on, as TypeScript narrows it:
// `x = "five"; x.length` read a number's length (#2073)
function never() { return false; }

function main() {
    let x: number | string = 5;
    x = "five";
    assert(typeof x == "string", "string after assignment");
    assert(x.length == 4, "string length");

    let y: number | string = "s";
    const c = never();
    if (c) y = 3;
    assert(typeof y == "string", "assigned in a branch not taken");

    let z: number | string = "q";
    let sum = 0;
    for (let i = 0; i < 2; i++) {
        z = i;
        sum += z + 1;
    }
    assert(sum == 3, "an integer given is the union's number");
    assert(typeof z == "number", "number after the loop");

    // a closure reads a narrowed let that is assigned again as the variable, not the value narrowed then
    let q: number | string = "s";
    q = 1;
    const g = () => q;
    q = "late";
    assert(g() == "late", "closure after a later assignment");

    let p: number | string = "s";
    if (typeof p == "string") {
        const h = () => p;
        p = "later";
        assert(h() == "later", "closure in a narrowing test");
    }

    // ...and one never assigned again stays narrowed in it
    let t: string | number = "ab";
    if (typeof t == "string") {
        const len = () => t.length;
        assert(len() == 2, "narrowed in the closure");
    }

    print("done.");
}
