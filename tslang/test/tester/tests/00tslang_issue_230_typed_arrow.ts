// TSLANG 230: callable interfaces naming each other, given an arrow whose parameters are typed but whose result is
// not (`(x: number) => { ... return (s: string) => ... }`): it returns the closure it makes, which an adapter now
// casts to the interface it is given as. It was "return type '(p0: string) => A' is not 'B'". Not -mm=own: these
// closures return themselves, a second reference to themselves there.

interface A { (x: number): B }
interface B { (s: string): A }

let trail = "";

function main() {
    const a: A = (x: number) => {
        trail += "x" + x;
        return (s: string) => {
            trail += "s" + s;
            return a;
        };
    };
    a(1)("q")(2);
    assert(trail == "x1sqx2", "typed parameters, a block body");

    trail = "";
    const b: A = (x: number) => (s: string) => {
        trail += "s" + s + x;
        return b;
    };
    b(1)("q");
    assert(trail == "sq1", "typed parameters, an expression body");

    print("done.");
}
