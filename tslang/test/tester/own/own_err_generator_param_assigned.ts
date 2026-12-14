// -mm=own rejects (#1358): a generator that assigns its own parameter. The generator's state borrows the caller's value
// through the parameter's cell, so the assignment in its `next` would free that value (it crashed, the caller freeing it
// again), and the new value would be owned by nobody.
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
function* gen(c: S, i: number) {
    yield c.v[0];
    c = new S(i + 1);
    yield c.v[0];
}
function main() {
    let total = 0;
    for (let i = 0; i < 3; i++) {
        const a = new S(i);
        for (const n of gen(a, i)) { total += n; }
        total += a.v[0];
    }
    print(total);
}
