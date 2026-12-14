// -mm=own (#1391): `p.v = (p = mkK(), new V(5))` names the field of the object `p` owns, then gives `p` another value -
// releasing the one named, its only owner - and the store then wrote into the freed object (a parameter the callee
// owns, `k`, and a local `let`, `l`). The old object is kept until the store, then released, as -mm=rc holds it
// (holdFieldObjectForWrite). Same output as rc.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class K { v: V = new V(1); u: V = new V(2); }
@noinline function mkK(): K { return new K(); }
function churn() { const hold: K[] = []; for (let i = 0; i < 64; i++) { hold.push(new K()); } }
function k(p: K): number {
    p.v = (p = mkK(), churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x;
}
function l(): number {
    let p = mkK();
    p.v = (p = mkK(), churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x;
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += k(mkK()) + l();
    }
    print(s);
}
