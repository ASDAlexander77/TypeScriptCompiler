// -mm=own --own-fallback=count: a record that borrows a field (`{ v: n.v }`) given to a function that writes the
// field through its parameter (`p.v = mv(9)`) and also calls one that assigns any global, so what the call destroys
// is not known (no drop places). The record was taken as only lent: the write released `n.v`, still `n`'s, and
// `n`'s release freed it again (mm_fuzz --own-fallback 1580089r, 0xC0000005). The callee's body now says it writes
// through the parameter, so the record is kept and counted, as rc's.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class N { v: V; constructor(v: V) { this.v = v; } }
interface IX { v: V; }
class H { n: N = new N(new V(0)); }
const HG = new H();
let G: N = new N(new V(1));
@noinline function mv(i: number): V { return new V(i); }
function touch(n: N): number { G = G; return n.v.x; }
function write(p: IX): number {
    p.v = mv(9);
    return p.v.x + touch(HG.n);
}
function churn() {
    const hold: N[] = [];
    for (let i = 0; i < 64; i++) {
        hold.push(new N(new V(777)));
    }
}
function main() {
    const n = new N(new V(5));
    let total = 0;
    for (let i = 0; i < 200; i++) {
        total += write({ v: n.v });
        churn();
        total += n.v.x + n.v.w.x;
    }
    assert(total == 200 * (9 + 0 + 5 + 5), "total");
    print("done.");
}
