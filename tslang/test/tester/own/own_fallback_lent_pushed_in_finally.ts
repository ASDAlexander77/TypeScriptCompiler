// -mm=own --own-fallback=count: `n` is a result lent from `k9.n`, pushed into `k9.arr` in a `finally` (built twice,
// for the normal way out and the unwinding one) and then `k9.n` is replaced. Refused without the flag; counted with it.
class V { x: number; constructor(x: number) { this.x = x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
class K { n: N = mk(1); arr: N[] = [mk(2)]; }
function g(k: K, p: N): N { return p; }
function main() {
    let s: number = 0;
    const k9 = new K();
    const n: N = g(k9, k9.n);
    k9.n = mk(7);
    try {
        s += n.v.x;
    } finally {
        k9.arr.push(n);
    }
    print(s, k9.arr.length);
    assert(s == 1 && k9.arr.length == 2 && k9.arr[1].v.x == 1);
}
