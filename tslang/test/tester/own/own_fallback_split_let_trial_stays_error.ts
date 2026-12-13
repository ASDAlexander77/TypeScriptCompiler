// -mm=own --own-fallback=count (mm_fuzz 1472r, after #1308): `n12`, given `HG.n` and, in a comma, `mk(i + 2)`, is split by
// the dry run's repair (its fresh values into a holder, splitBorrowingLets), and the values the reports name are counted
// where they are (countRefusedValues). #1308's repair of the `let`s only the trial run sees counted `n12`'s slot too:
// two owners, and a crash. It leaves a split `let` alone, so the program stays refused, as before #1308.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(0)); }
@noinline function mk(i: number): N { return new N(new V(i)); }
let G: N = mk(9);
const HG = new H();
const GA: N[] = [mk(7)];
function g6(p7: N, p8: V): N {
    if (GA[0].items[0].x > 5) { return GA[0]; }
    return p7;
}
function f9(p10: N, p11: N): number {
    let acc: number = 0;
    return acc + G.v.w.x;
}
function main() {
    let s: number = 0;
    let n12: N = HG.n;
    for (let i = 0; i < 20; i++) {
        if (n12.v.a[0] > 5) {
        } else {
            n12 = g6((n12 = mk(i + 2), HG.n), n12.v);
        }
        if (HG.n.v.x > 1) {
        } else {
            n12 = HG.n;
            s += f9((G = mk(1), G), G);
        }
    }
}
