// -mm=own rejects, with --own-fallback=count too: `n` borrows `k.n` through `g`, which hands back what it is given,
// and `k.self().swapIn()` frees `k.n` before `f` is given `n` in a `finally`. The fallback holds such a borrow until the
// function exits, but `f` keeps what it is given (it assigns its parameter), so the `finally` moves it as the exception
// leaves and none of its counts is given back there (UnwindReleasePass): the error stays. Once it was built with no
// count at all and read the freed node (mm_fuzz --classes --own-fallback 760261, the program own repaired).
class V { x: number; constructor(x: number) { this.x = x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
class K {
    n: N = mk(1);
    arr: N[] = [mk(2)];
    self(): this { return this; }
    swapIn(): this { this.n = mk(8); return this; }
}
function f(kept: N): number { const x = kept.v.x; kept = mk(5); return x; }
function g(k: K, p: N): N { return p; }

function main() {
    let s: number = 0;
    const k9 = new K();
    const k10 = new K();
    const n: N = g(k10, k9.n);
    k9.self().swapIn();
    for (let i = 0; i < 3; i++) {
        try {
            k9.arr.push(mk(i));
        } finally {
            s += f(n);
        }
    }

    print(s);
}
