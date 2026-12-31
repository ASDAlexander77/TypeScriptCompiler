// -mm=own: `let v` is moved into the record `r`, which is moved into the array (#2871). It was refused.
class V {
    constructor(public x: number) {}
}

function main() {
    let v = new V(1);
    const r = { v: v };
    const a: { v: V }[] = [];
    a.push(r);
    assert(a[0].v.x == 1);
    print("done.");
}
