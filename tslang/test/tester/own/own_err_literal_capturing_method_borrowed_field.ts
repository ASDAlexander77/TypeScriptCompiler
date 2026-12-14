// #1362: a literal with a method that captures, and a field it only borrows ('d.v'), returned: nothing is taken out
// of the field - the return is a borrow of 'd.v', refused
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
function st(c: S, d: S) { const o = { f: () => c.x, a: d.v }; o.f(); return o.a; }
function main() {
    let total = 0;
    for (let i = 0; i < 10; i++) {
        const d = new S(i); total += st(new S(i), d)[0];
    }
    print(total);
}
