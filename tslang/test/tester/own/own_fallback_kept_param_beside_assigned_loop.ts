// -mm=own --own-fallback=count: a parameter a closure reads after it is given to a function that keeps it (`keep(p6)`),
// in a function that also gives another parameter a new value (`p7 = mk(1)`). Counted and held as the closure needs,
// the parameter is still moved into the call: it lived through a double free when the signature pass had it released
// at the exits (#1278). Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class N { constructor(public v: V) {} }
@noinline function mk(i: number): N { return new N(new V(i)); }
function keep(p3: N): N { p3 = mk(2); return p3; }
function churn() { const hold: N[] = []; for (let i = 0; i < 8; i++) { hold.push(new N(new V(777))); } }
function f5(p6: N, p7: N): number {
    const c9 = (): number => p6.v.x + p6.v.a.length;
    p7 = mk(1);
    keep(p6);
    churn();
    return c9() + p7.v.x;
}
function main() { let t: number = 0; for (let i = 0; i < 30000; i++) { t += f5(mk(i), mk(3)); } print(t); }
