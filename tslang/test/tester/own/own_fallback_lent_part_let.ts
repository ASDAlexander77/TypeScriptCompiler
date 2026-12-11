// -mm=own --own-fallback=count: `k15` is counted (a closure made in a loop captures it), and `let n16 = k15.at(i)` is
// given what `at` lends, an element of `k15.arr` - another object than `k15`. Taken for `k15` itself, `n16` was left
// out of own's checks and kept rc's release at the end of its scope, of a count own's `at` never took: the element
// was freed under the array that held it (mm_fuzz --deep --own-fallback, 640063). A lent result is the value it was
// lent from only when the call hands back its argument itself (lentRootOf), and a release of one that stays gets the
// count rc's callee would have taken (addLentResultCounts). Without the flag the closure borrows `k15`, a
// named const (it was refused until the upcast was seen as one, mm_fuzz 1235187r).
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
type KF = (x: N) => number;
class K {
    arr: N[] = [mk(2), mk(3)];
    @lends("this") at(i: number): N { return this.arr[i % this.arr.length]; }
    first(): N { return this.arr[0]; }
}
@noinline function apply(fn: KF, x: N): number { return fn(x); }
class KS extends K {
}
let G: N = mk(9);
function g10(p11: K, p12: K, p13: N): N {
    return p13;
}
function main() {
    let s: number = 0;
    const k14: K = new K();
    const k15: K = new KS();
    try {
    } catch (e) {
    }
    for (let i = 0; i < 3; i++) {
        s += apply((x: N): number => x.v.x + k15.first().v.x, mk(2));
        let n16: N = k15.at(i + 8);
    }
    churn();
    assert(k15.arr[0].v.x == 2 && k15.arr[1].v.x == 3, "the elements are still the array's");
    assert(s == 12, "sum");
    print("done.");
}
