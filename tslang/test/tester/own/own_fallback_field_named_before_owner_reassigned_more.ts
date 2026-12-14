// -mm=own --own-fallback=count and -mm=rc (#1400, #1401): a field named through the object a local owns, the local
// given another value before the store. Plain own refuses both reads; the flag counts them:
//  - a nested field (`p.v.w = (p = mkK(), ..)`): `p.v` goes with `p`'s object, kept until the store (#1400; rc crashed:
//    it held only an object read straight out of the local);
//  - after a move on some paths (`p.v = (c ? take(p) : 0, p = mkK(), ..)`): the field is stored in a block after the
//    branch, the local given its new value there (#1401).
// Same output as rc and node.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class K { v: V = new V(1); u: V = new V(2); }
@noinline function mkK(): K { return new K(); }
function churn() { const hold: K[] = []; for (let i = 0; i < 64; i++) { hold.push(new K()); } }
let T: K[] = [];
function take(k: K): number { T[0] = k; return 0; }
function nested(): number {
    let p = mkK();
    p.v.w = (p = mkK(), churn(), new W(5));
    churn();
    return p.v.w.x + p.u.w.x;
}
function afterMove(i: number): number {
    let p = mkK();
    p.v = ((i % 2 == 0) ? take(p) : 0, p = mkK(), churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x + (T.length > 0 ? T[0].v.x + T[0].v.w.x : 0);
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += nested() + afterMove(i);
    }
    print(s);
}
