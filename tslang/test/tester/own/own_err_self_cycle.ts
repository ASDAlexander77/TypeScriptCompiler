// -mm=own rejects an object stored into a field of itself: it would own itself, a cycle no single
// owner frees (USER RULING 11-30). Reported at the store. The same program runs under gc, rc and none.
class A {
    constructor(public v: number) {}
    self?: A;
}
function main() {
    const a = new A(1);
    a.self = a;
    print(a.v, a.self.v);
    print("done.");
}
