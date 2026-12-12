// A function returning a global's object (`return HG.n`) has its result counted under --own-fallback=count:
// the global keeps owning the object. A field read out of that result and given to `new Shared<V>` at the
// top level, in a loop's body, never read after: the Shared handle is released at once. The field is
// taken out right at the read (#1260), so the object's other owner keeps its field and the value gains an
// owner first; taken out at the temporary's release, it added a count to a block the Shared had freed.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(5)); }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K {
    n: N = mk(1);
}
class KS extends K {
}
const HG = new H();
function g2(p3: N, p4: N): N {
    return HG.n;
}
const k12: K = new KS();
for (let i = 0; i < 100; i++) {
    const n16: N = g2(HG.n, k12.n);
    let sh17: Shared<V> = new Shared<V>(n16.v);
    churn();
}
churn();
assert(HG.n.v.x == 5 && HG.n.v.w.x == 5 && HG.n.v.a[0] == 5, "the global's field");
assert(k12.n.v.x == 1, "k12");
print("done.");
