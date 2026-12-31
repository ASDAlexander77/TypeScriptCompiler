// A generic function with a default whose signature names a generic class by its name alone, in either order (#2880: "can't
// instantiate function")
function readAbove<T = int>(h: Later): int { return h.n; }
class Later<T = int> { n: int = 3; v: T; constructor(v: T) { this.v = v; } }
function readBelow<T = int>(h: Later): int { return h.n; }
function makeAbove<T = int>(x: T): Later { return new Later(4); }
function each<T = int>(hs: Later[], f: (h: Later) => int): int { let s = 0; for (const h of hs) s += f(h); return s; }
class Uses<T = int> { h: Later = new Later(1); take(h: Later): int { return h.n + this.h.n; } }

function main() {
    const h = new Later(1);
    assert(readAbove(h) == 3 && readBelow(h) == 3, "a parameter");
    assert(makeAbove(7).v == 4, "a result");
    assert(each([h, new Later(2)], (x) => x.n) == 6, "in a list and a callback");
    assert(new Uses().take(new Later(3)) == 6, "in a class");
    print("done.");
}
main();
