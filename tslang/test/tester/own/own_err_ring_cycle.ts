// -mm=own rejects a ring of three objects: `c` keeps `a` (C's constructor), `b` keeps `c`, then `b`
// moves into `a.inner` - `b` would own itself through `c` and `a`, a cycle no single owner frees
// (USER RULING 11-30). Reported at the store that closes it. The same program runs under gc, rc and none.
class C { constructor(public v: A) {} }
class B { constructor(public v: C) {} }
class A {
    constructor(public v: number) {}
    inner?: B;
}
function main() {
    const a = new A(1);
    const c = new C(a);
    const b = new B(c);
    a.inner = b;
    print(a.v, a.inner.v.v.v);
    print("done.");
}
