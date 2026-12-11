// -mm=own --own-fallback=count: `{ v: n11.items[0], ... }`, a record whose field `v` borrows the element, given to
// `f1`, which overwrites `p3.v`. The element read was held until the exit (holdReadUntilExit), but the record's
// field has no count of its own (it borrows it), so `f1`'s release of the field's old value took the hold's count,
// and the hold's release at the exit freed the element `G.items[0]` still held (mm_fuzz --own-fallback --classes
// 1410210; the compiler before too). Such a read is not held: plain own's errors stay.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
interface IY { v: V; items: V[]; }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
class K {
    n: N = mk(1);
    tag: number = 0;
    head(): N { return this.n; }
    copyFrom(x: N): this { this.tag += x.v.x; return this; }
}
let G: N = mk(3);
function f1(p2: N, p3: IY): number {
    let acc: number = 0;
    G = G;
    p3.v = p2.v;
    return acc + p2.v.x;
}
function g7(p8: K, p9: K, p10: N): N {
    let acc: number = 0;
    let n11: N = G;
    const n12 = p9.head();
    acc += f1(n12, { v: n11.items[0], items: [mv(3)] });
    return n11;
}
const k14 = new K();
const k15 = new K();
for (let i = 0; i < 20; i++) {
    k14.copyFrom(g7(new K(), new K(), (G = mk(i + 6), k15.head())));
}
