// -mm=own --own-fallback=count: a `let` declared from a call that hands back its argument, a held read of a global's
// field (`g10(HG.n, HG.n)`), captured by a closure, and the field given a new value: the call's result is counted with
// the read, and the `let` releases it where it ends - it takes a count of its own right after the call, as rc's callee
// gives one (#1283: a double free, after a few rounds a crash)
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(0)); }
@noinline function mk(i: number): N { return new N(new V(i)); }
const HG = new H();
function g10(p11: N, p12: N): N { return p11; }
let s = 0;
function f() {
    for (let i = 0; i < 200000; i++) {
        let n16: N = g10(HG.n, HG.n);
        HG.n = mk(5);
        const c17 = (): number => n16.v.get();
        s += c17() + n16.items.length;
    }
}
f();
print(s);
