// -mm=own --own-fallback=count: `n` is a result lent from `k9.n` (`g(p) { return p; }`), counted, and given to `f`,
// which keeps its second parameter. Each call that keeps it gets a count of its own. A `finally` is built twice, for
// the normal way out of the `try` and the unwinding one, and only the first copy of the call was found keeping it: the
// other's callee released a count it was never given and freed `k9.n` (mm_fuzz --classes --own-fallback 760261). A
// keeping call in a `try` inside it is an invoke, never the one found, and went without one too. Refused without the
// flag.
class V { x: number; constructor(x: number) { this.x = x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
interface IX { v: V; }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const h: N[] = []; for (let i = 0; i < 64; i++) { h.push(mk(777)); } }
class K { n: N = mk(1); arr: N[] = [mk(2)]; }
function f(p: IX, kept: N): number { kept = mk(5); return p.v.x; }
function g(k: K, p: N): N { return p; }

function main() {
    let s: number = 0;
    const k9 = new K();
    const k10 = new K();
    const n: N = g(k10, k9.n);
    for (let r = 0; r < 50; r++) {
        for (let i = 0; i < 20; i++) {
            try { k9.arr.push(mk(i)); } finally { s += f(n, n); }
            try {
                try { if (i == 7) throw 1; } finally { s += f(n, n); }
            } catch (e) {
            } finally {
                s += f(n, n);
            }
        }

        churn();
        k9.arr.length = 1;
    }

    assert(s == 50 * 20 * 3, "every call read n");
    assert(n.v.x == 1 && k9.n.v.x == 1, "k9.n is still whole");
    print("done.");
}
