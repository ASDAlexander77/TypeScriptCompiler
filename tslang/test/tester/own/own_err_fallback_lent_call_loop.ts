// -mm=own refuses this, with --own-fallback=count too (#1303, mm_fuzz --own-fallback 2230): `v9` borrows `n8.v`, `n8`
// is given new values, and `v9.get()` is called in a loop. The flag counted the borrow for the call - a count right
// after the read, given back after the call - but the call runs three times for one read: the object was given back
// three times, freed, and read (rc prints `c2 3`; the flag printed garbage and failed the assert).
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function g1(p2: N, p3: N, p4: boolean): N {
    for (let j5 = 0; j5 < 3; j5++) {
        p3 = mk(j5 + 1);
    }
    return p3;
}
function main() {
    let s: number = 0;
    let n8: N = g1(mk(7), mk(7), 8 > 5);
    const v9 = n8.v;
    for (let i = 0; i < 1; i++) {
        let a10: N[] = [mk(i + 5), mk(1), mk(i + 2)];
        n8 = g1(mk(i + 3), (n8 = mk(i + 2), mk(i + 9)), i % 2 == 0);
        for (let j12 = 0; j12 < 3; j12++) {
            let n15: N = g1(n8, n8, j12 % 3 == 0);
            s += v9.get();
        }
    }
    print("c2", v9.a[0]);
    assert(v9.a[0] == 3, "c2");
}
