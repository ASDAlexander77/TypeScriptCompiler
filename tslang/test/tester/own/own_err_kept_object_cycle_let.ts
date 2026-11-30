// -mm=own rejects the cycle of own_err_kept_object_cycle with `b` a `let` and `bb` pushed into an
// array field of `b`: the push closes the cycle. The same program runs under gc, rc and none.
class B { constructor(public v: A) {} }
class A {
    constructor(public v: number) {}
    list: B[] = [];
}
function main() {
    let b = new A(1);
    const bb = new B(b);
    b.list.push(bb);
    print(b.v, b.list[0].v.v);
    print("done.");
}
