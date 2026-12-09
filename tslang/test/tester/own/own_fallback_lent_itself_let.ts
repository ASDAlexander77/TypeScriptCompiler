// -mm=own --own-fallback=count: `let n = g(k, (G = mk(i), GA[0]), ...)` of a `g` that hands back its second argument
// itself, an element of the global array. `n` kept rc's release at the end of its scope, of the count rc's `g` takes
// for its return and own's does not: the element was freed under the array (mm_fuzz --deep --own-fallback). The
// release that stays gets that count, taken right after the call (addLentResultCounts).
class V { x: number; constructor(x: number) { this.x = x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(mk(777)); } }
class K { tag: number = 0; }
let G: N = mk(3);
let GS: Shared<V> = new Shared<V>(mv(9));
const GA: N[] = [mk(2)];
function g(p: K, q: N, flag: boolean): N {
    GS.value = mv(1);
    return q;
}

function main() {
    const k: K = new K();
    let s: number = 0;
    for (let i = 0; i < 3; i++) {
        let n: N = g(k, (G = mk(i + 7), GA[0]), k.tag > 1);
        churn();
        s += n.v.x;
    }

    churn();
    assert(GA[GA.length - 1].v.x == 2, "the element is still the array's");
    assert(s == 6, "sum");
    print("done.");
}
