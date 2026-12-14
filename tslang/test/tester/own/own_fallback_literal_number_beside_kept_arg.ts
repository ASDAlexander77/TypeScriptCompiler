// -mm=own --own-fallback=count: a call that keeps one argument (d.v, a parameter's field, counted) and is given a number
// read out of an object literal whose method captures a parameter: the number holds nothing of the literal's box, so
// the count stays (#1360 review: it was refused for that number). Read after the array is reused.
class S {
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
const arrs: number[][] = [];
function keep2(a: number[], n: number) { arrs.push(a); return n; }
function st(c: S, d: S) { const o = { f: () => c.x, n: 7 }; const r = keep2(d.v, o.n); return r + o.f(); }
function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        const d = new S(i); total += st(new S(i), d) + arrs.pop()[0];
    }
    print(total);
}
