// -mm=own --own-fallback=count: a call's result that borrows a global's field (`g2(.., HG.n)`), held until the exit,
// given to a `let` that is returned: the `let` keeps rc's count (mm_fuzz --own-fallback --deep 1440211r - not held,
// its `let`'s retain went and the result was returned with no count, then freed twice).
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(0)); }
interface IY { v: V; items: V[]; }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K {
    n: N = mk(1);
    head(): N { return this.n; }
}
class KS extends K {
}
let G: N = mk(8);
const HG = new H();
function g2(p3: N[], p4: N): N {
    return p4;
}
function g12(p13: N, p14: IY): N {
    let n15: N = g2([mk(8), HG.n, HG.n], HG.n);
    return n15;
}
const k18: K = new KS();
G = g12(k18.head(), { v: mv(1), items: [mv(8)] });
G = mk(4);
churn();
print("c2", HG.n.items[0].x);
assert(HG.n.items[0].x == 0, "c2");
