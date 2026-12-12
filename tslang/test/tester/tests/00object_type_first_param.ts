// A function field whose first parameter is an object type is a function, not a method whose `this` is that object:
// called through the field, it gets the argument given (since object-literal references an object type was taken for a
// method's `this`)
type P = { a: number };

function apply(h: { f: (o: P, k: number) => number }, o: P) { return h.f(o, 10); }

function main() {
    const v = { f: (o: P, k: number) => o.a * k };
    assert(v.f({ a: 2 }, 3) == 6, "called on the literal");
    assert(apply(v, { a: 4 }) == 40, "called through a parameter");

    const fs: ((o: P) => number)[] = [(o: P) => o.a + 1, (o: P) => o.a * 2];
    assert(fs[0]({ a: 5 }) == 6 && fs[1]({ a: 5 }) == 10, "an array of them");
    print("done.");
}
