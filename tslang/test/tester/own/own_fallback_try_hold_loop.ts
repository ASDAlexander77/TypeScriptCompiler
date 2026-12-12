// -mm=own --own-fallback=count: a borrow freed under it (`n = g(k, k.n); k.swapIn()`) is held in a hidden local until
// the function exits (holdReadUntilExit), in functions with a `try` too: given back at each `return` and at each
// `throw` that leaves the function (run5), and, where the exception leaves through a `finally`, by UnwindReleasePass
// (run7, run8). Past a `catch` that rethrows (run2), nested `try`s (run3), held inside a `try` (run4) and a `catch`
// (run6), a closure capturing a parameter given away (use9). Looped with throws through each and large nodes, so a
// missing release leaks and an extra one frees what is still read.
class V { x: number; pad: number[] = []; constructor(x: number) { this.x = x; for (let k = 0; k < 300; k++) this.pad.push(k); } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
class K { n: N = mk(1); swapIn(): this { this.n = mk(8); return this; } }
function g(k: K, p: N): N { return p; }
@noinline function mayThrow(i: number): number { if (i % 3 == 0) throw "x"; return i % 7; }
function f(kept: N): number { return kept.v.x + kept.v.pad.length; }
@noinline function keep(q: N): N { q = mk(5); return mk(1); }
function run2(i: number): number {
    const k = new K(); const n: N = g(k, k.n); k.swapIn();
    try { return mayThrow(i); } catch (e) { if (i % 2 == 0) throw e; return f(n); }
}
function run3(i: number): number {
    let s = 0; const k = new K(); const n: N = g(k, k.n); k.swapIn();
    try { try { s += mayThrow(i); } finally { s += 1; } s += mayThrow(i + 1); } catch (e) { s += f(n) + 3; }
    return s;
}
function run4(i: number): number {
    let s = 0; const k = new K();
    try { const n: N = g(k, k.n); k.swapIn(); s += mayThrow(i); s += f(n); } catch (e) { s += 5; }
    return s;
}
function run5(i: number): number {
    const k = new K(); const n: N = g(k, k.n); k.swapIn();
    if (i % 3 == 0) { let m = n; throw m; }
    return f(n);
}
function run6(i: number): number {
    let s = 0; const k = new K();
    try { s += mayThrow(i); } catch (e) { const n: N = g(k, k.n); k.swapIn(); s += f(n); }
    return s;
}
function run7(i: number): number {
    const k = new K(); const n: N = g(k, k.n); k.swapIn();
    if (i % 4 == 0) { throw "early"; }
    try { return f(n) + mayThrow(i); } finally { k.n = mk(3); }
}
function run8(i: number): number {
    const k = new K(); const n: N = g(k, k.n); k.swapIn();
    try { return f(n) + mayThrow(i); } finally { if (i % 2 == 0) mayThrow(0); }
}
function use9(p: N, i: number): number {
    const fc = (x: N): number => x.v.x + p.v.x + p.v.pad.length;
    const r = keep(p);
    try { return fc(r) + mayThrow(i); } finally { if (i % 2 == 0) fc(mk(3)); }
}
function main() {
    let t = 0;
    for (let i = 0; i < 10000; i++) {
        try { t += run2(i); } catch (e) { t += 1; }
        t += run3(i);
        t += run4(i);
        try { t += run5(i); } catch (e) { const q = e as N; t += q.v.x + q.v.pad.length; }
        t += run6(i);
        try { t += run7(i); } catch (e) { t += 2; }
        try { t += run8(i); } catch (e) { t += 3; }
        try { t += use9(mk(i), i); } catch (e) { t += 4; }
    }
    print(t);
}
