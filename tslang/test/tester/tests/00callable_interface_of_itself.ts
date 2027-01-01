// An interface of one call signature that names itself through a union or an array stays one type everywhere, and is a
// function to `typeof` (#3042).
type V = number | F;
interface F { (a: V): V; }
type W = number | boolean | G;
interface G { (...a: W[]): W; }
type L = number | H;
interface H { (a: L[]): number; }

function kind(v: V) {
    if (typeof v === "function") {
        const r = v(5);
        return "function " + (typeof r === "number" ? r : -1);
    }

    return typeof v === "object" ? "object" : "number " + v;
}

function main() {
    const twice: F = (a) => (a as number) * 2;
    const held: V = twice;
    assert(typeof held === "function" && typeof held !== "object", "typeof");
    assert(typeof twice === "function", "typeof of the interface itself");
    assert(twice(3) === 6, "called");
    assert(kind(twice) == "function 10" && kind(3) == "number 3", "narrowed");

    const add: G = (a, b) => (a as number) + (b as number);
    assert(add(1, 2) === 3, "a rest parameter");

    const count: H = (a) => a.length;
    assert(count([1, 2, 3]) == 3, "an array of it");
}

main();
print("done.");
