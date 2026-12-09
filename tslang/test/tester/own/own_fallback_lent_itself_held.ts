// -mm=own --own-fallback=count: `k20.self()` hands back `k20` itself and is held (it is read past a call that may
// free it), and rc's release of that temporary at the end of the statement stays. The count the hidden local took was
// taken for the one rc's callee takes for its return, so none was added: `k20` lost one count each round and was freed
// while still used (mm_fuzz --deep --own-fallback, 700204). A held count is the local's own; the callee's is taken
// beside it (addLentResultCounts). Refused without the flag.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
interface IY { v: V; items: V[]; }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
type KF = (x: N) => number;
class K {
    arr: N[] = [mk(2), mk(3)];
    cb: Shared<KF> | null = null;
    tag: number = 0;
    first(): N { return this.arr[0]; }
    self(): this { return this; }
    copyFrom(x: N): this { this.tag += x.v.x; return this; }
    run(x: N): number { const f = this.cb; if (f) { return f.value(x); } return x.v.x; }
    add(x: N): this { this.tag += this.run(x); return this; }
}
function main() {
    const k19: K = new K();
    const k20: K = new K();
    for (let i = 0; i < 20; i++) {
        const n22 = k20.self().first();
        let iy23: IY = { v: mv(3), items: [mv(i + 5)] };
        iy23 = { v: mv(1), items: [n22.items[0]] };
        k20.add(n22).self().copyFrom(k20.first());
    }

    assert(k20.arr.length == 2 && k20.first().v.x == 2, "k20 is still whole");
    print("done.");
}
