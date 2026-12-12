// -mm=own: a parameter given to a function that keeps it, in a function that also gives another parameter a new value
// (`p7 = mk(1)`), is taken on every path: the call moves it (`__own_kept_param_taker`), and it is not released at the
// exits. The signature pass's answer from its first round, when only `p7` was known kept, was used in the later rounds,
// and `p6` was released at the exits instead (#1278).
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 4; k++) this.a.push(k); } }
class N { constructor(public v: V) {} }
@noinline function mk(i: number): N { return new N(new V(i)); }
function keep(p3: N): N { p3 = mk(2); return p3; }
function f5(p6: N, p7: N): number {
    p7 = mk(1);
    keep(p6);
    return p7.v.x;
}
function main() { let t: number = 0; for (let i = 0; i < 1000; i++) { t += f5(mk(i), mk(3)); } print(t); }
