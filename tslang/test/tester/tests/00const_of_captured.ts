// A `const` given the value of a captured variable holds it when the variable is given another value, by the closure itself
// or by a call (#2666): under -mm=rc it read freed memory, as a text did under -mm=own.

class C { t: string; constructor(s: string) { this.t = s; } get(): string { return this.t; } }
interface Named { t: string; }

function mk(i: number): C { return new C("c" + i); }
function twice(f: (x: string) => void) { f("a"); f("b"); }

function texts() {
    let m = "s", n = 0;
    twice(x => { m += x; const held = m; m += "!"; n += held.length; });
    assert(n == 6, "text added to");

    let k = "s", n2 = 0;
    twice(x => { k = k + x; const held = k; k = "new" + x; n2 += held.length; });
    assert(n2 == 7, "text assigned");

    let z = "z" + 1, w = "";
    const set = (x: string) => { z = "z" + x + x; };
    twice(x => { const held = z; set(x); w = w + held + ","; });
    assert(w == "z1,zaa,", "text set by a call");
}

function objects() {
    let c = mk(1), r = "";
    twice(x => { const held = c; c = mk(2); r = r + held.t + ","; });
    assert(r == "c1,c2,", "object");

    let i = mk(1), r2 = "";
    twice(x => { const held: Named = i; i = mk(2); r2 = r2 + held.t + ","; });
    assert(r2 == "c1,c2,", "through an interface");

    let b = mk(1), r3 = "";
    twice(x => { const get = b.get; b = mk(2); r3 = r3 + get() + ","; });
    assert(r3 == "c1,c2,", "a method of it");

    let u: C | null = mk(1), r4 = "";
    twice(x => { const held = u; u = null; r4 = r4 + (held ? held.t : "none") + ","; });
    assert(r4 == "c1,none,", "or null");

    let a = [1, 2, 3], l = 0;
    twice(x => { const held = a; a = [4, 5]; l = l + held.length + held[0]; });
    assert(l == 10, "array");

    let o = { s: "o" + 1 }, r5 = "";
    twice(x => { const held = o; o = { s: "p" + x }; r5 = r5 + held.s + ","; });
    assert(r5 == "o1,pa,", "record");
}

function deeper() {
    let c = mk(1), r = "";
    twice(x => { twice(y => { const held = c; c = mk(2); r = r + held.t; }); });
    assert(r == "c1c2c2c2", "two functions deep");
}

function main() {
    for (let i = 0; i < 20; i++) { texts(); objects(); deeper(); }
    print("done.");
}
