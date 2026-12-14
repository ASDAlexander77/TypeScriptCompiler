// #1361: the same with a local the literal borrows the field of, and another field beside it
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
const arrs: number[][] = [];
function st(c: S) {
    const d = new S(c.x);
    const o = { a: d.v, n: 1 };
    arrs.push(o.a);
    return o.n;
}
function main() {
    let total = 0;
    for (let i = 0; i < 300000; i++) {
        total += st(new S(i)) + arrs.pop()[0];
    }
    print(total);
}
