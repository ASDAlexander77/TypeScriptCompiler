// -mm=own --own-fallback=count: fuzz 1073r (#1278). Plain own refuses it; with the flag it runs. 'f5' gives its parameter
// 'p6', read by the closure 'c9', to 'g2', which keeps it, and gives 'p7' a new value: the signature pass's answer from
// its first round (only 'p7' kept) had 'p6' released at the exits, and the hold of 'p6' for the closure gave that
// release back after the move into 'g2' had erased it - a double free.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(0)); }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
const HG = new H();
function g2(p3: N, p4: N): N {
    p3 = mk(2);
    return HG.n;
}
function f5(p6: N, p7: N, p8: boolean): number {
    let acc: number = 0;
    let c9: () => number = (): number => p6.v.a[0];
    const n11: N = g2((p7 = mk(1), p6), mk(1));
    return acc + c9();
}
let s: number = 0;
s += f5((HG.n = mk(1), mk(6)), HG.n, HG.n.items[0].x > 7);
churn();
