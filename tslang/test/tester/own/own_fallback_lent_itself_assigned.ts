// -mm=own --own-fallback=count: `p = g(GA[0], p.v)` of a `g` that hands back its first argument itself, an element of
// the global array, assigned to a parameter. The element is counted and held (it is read out of a place and kept), but
// the variable it is assigned to gave back, at its releases, the count rc's `g` takes for its return and own's does
// not: the element was freed under the array, and a later allocation read in its place (mm_fuzz --deep
// --own-fallback, 660293: 777 for 8). That count is taken right after the call (addLentResultCounts). Refused without
// the flag.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(mk(777)); } }
const GA: N[] = [mk(8)];
function g(p: N, q: V): N {
    return p;
}

function f(p: N): number {
    let acc: number = 0;
    p = g(GA[0], p.v);
    return acc + p.v.w.x;
}

function main() {
    let s: number = 0;
    for (let i = 0; i < 4; i++) {
        s += f(GA[0]);
        churn();
    }

    assert(GA[0].v.x == 8, "the element is still the array's");
    assert(s == 32, "sum");
    print("done.");
}
