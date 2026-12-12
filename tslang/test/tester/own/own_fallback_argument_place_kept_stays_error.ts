// -mm=own --own-fallback=count still rejects: `n.items[0]` is given to `keep`, which keeps it, and a later argument
// gives `n` a new value before the call takes it. Counted, rc's retain after the read and the count the keeping call
// is given were both kept, with no release: one count too many, and every round's object leaked when looped (814 MB,
// 47 MB under rc). Only a read the call borrows is counted so.
class V { constructor(public x: number) {} }
class N { items: V[]; constructor(x: number) { this.items = [new V(x + 100)]; } }
class H { v: V | null = null; }
@noinline function mk(x: number) { return new N(x); }
@noinline function keep(h: H, v: V, z: number) { h.v = v; return v.x; }
function main() {
    let n = mk(1);
    const h = new H();
    print(keep(h, n.items[0], (n = mk(2), 0)), h.v!.x);
}
