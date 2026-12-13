// -mm=own --own-fallback=count still rejects: a closure that reads a captured variable and then assigns it (here, or through
// a call) before it returns or stores what it read - the cell gave that value back at the assignment, so a count taken
// for the return would be of freed memory (it crashed). rc itself crashes on the second shape.
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
function churn() {
    const junk: S[] = [];
    for (let i = 0; i < 64; i++) junk.push(new S(999));
}
function f(i: number) {
    let m: S | null = new S(i);
    const take = (): S | null => { const t = m; m = null; return t; };
    const gm = take();
    churn();
    return gm.x + gm.v[0];
}
function g(i: number) {
    let m = new S(i);
    const h = () => { const t = m; m = new S(1); return t; };
    const gm = h();
    churn();
    return gm.x + m.x;
}
function main() {
    print(f(1) + g(2));
}
