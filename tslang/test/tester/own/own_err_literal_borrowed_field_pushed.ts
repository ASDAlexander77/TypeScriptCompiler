// #1361: a field a literal only borrows (`{ a: c.v }`: 'c.v' is the parameter's) pushed into a global array straight
// from the literal: nothing is taken out of the field - the push keeps a borrow of 'c.v', as `arrs.push(c.v)` does
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
const arrs: number[][] = [];
function st(c: S) {
    const o = { a: c.v };
    arrs.push(o.a);
    return 1;
}
function main() {
    let total = 0;
    for (let i = 0; i < 300000; i++) {
        total += st(new S(i)) + arrs.pop()[0];
    }
    print(total);
}
