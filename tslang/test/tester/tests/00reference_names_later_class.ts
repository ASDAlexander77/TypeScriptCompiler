/// <reference path="00reference_names_later_class_used.ts" />
// A referenced file shares the global scope with the file that references it, and names its classes and types also where a
// signature does (#2881: "can't find type by name")
class Late { n: number = 3; e: Early = new Early(); again(): Late { return makeLate(); } }
interface Shape { n: number }
enum Color { Red, Blue }
class Sub extends Early { l: Late = makeLate(); }

function main() {
    assert(makeLate().n == 3, "returned");
    assert(makeLateFor<number>(1).n == 3, "returned by a generic function");
    assert(colorOf({ n: 5 }) == Color.Red && colorOf({ n: 1 }) == Color.Blue, "an interface and an enum");
    assert(makeLate().again().e.n == 5, "each names the other");
    assert(new Sub().l.n == 3, "a field of a subclass");
    const h: HasLate = { l: new Late() };
    assert(h.l.n == 3, "in an interface");
    print("done.");
}
main();
