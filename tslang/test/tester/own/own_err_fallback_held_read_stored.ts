// -mm=own --own-fallback=count: `let v5 = G.v` held until the exit (holdReadUntilExit) and stored into an element,
// `G.items[0] = v5`. A hold keeps the read alive until the function returns; it does not give the element a count,
// and `v5`, a borrowing let, gives none either: the element held G.v with no count of its own, and replacing G freed
// it twice (mm_fuzz --own-fallback 1400025r). The error about the store is not answered by the hold: plain own's
// errors stay.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
let G: N = mk(2);
function g1(p2: N, p3: N, p4: boolean): N {
    let v5: V = G.v;
    G.items[0] = v5;
    v5 = p3.v;
    return p3;
}
function main() {
    G = g1(mk(1), mk(1), G.v.a[0] > 8);
    churn();
    print(G.v.x);
}
