// -mm=own rejects: `b` moves into `bb` (B's constructor keeps it in a field), then `bb` moves into
// `b.inner` - each owns the other, a cycle no single owner frees. Reported at the store that closes
// it (USER RULING 11-30). The signature pass used to read `b` through `bb`'s new place, `b.inner.v`,
// itself read through `b` (operand does not dominate its use). Making `inner` @weak is the fix.
// The same program runs under gc, rc and none.
class B { constructor(public v: A) {} }
class A {
    constructor(public v: number) {}
    inner?: B;
}
function main() {
    const b = new A(1);
    const bb = new B(b);
    b.inner = bb;
    print(b.v, b.inner.v.v);
    print("done.");
}
