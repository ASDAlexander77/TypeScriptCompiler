// -mm=own --own-fallback=count: `{ v: n11.items[0], ... }`, a record whose field `v` borrows the element, given to
// `f1`, which overwrites `p3.v`. The element read was held until the exit (holdReadUntilExit), but the record's
// field had no count of its own (it borrows it), so `f1`'s release of the field's old value took the hold's count,
// and the hold's release at the exit freed the element `G.items[0]` still held (mm_fuzz --own-fallback --classes
// 1410210). That read was then not held, and plain own's errors stayed. Since #1305 the use of the record after
// `G` may be overwritten is the record's report, so the record is counted as rc's record (each field a count of its
// own, given back by its release): it prints what gc prints. Was own_err_fallback_held_read_record_field.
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
print(k14.tag, G.items[0].x, k15.n.v.x);
