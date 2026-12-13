// -mm=own --own-fallback=count: a borrow held until the function exits (holdReadUntilExit) that a `finally` the
// exception leaves the function through passes to a call that only lends it (`finally { s += f(n) }`). Since #1302 a
// call lent a value there is no move of it (OWN_CALL_MOVES_ATTR_NAME): UnwindReleasePass copies the hidden local's
// release and rc's release of the held call's result to that exit, the copy of one no touch of the other. Run1 holds a
// call's result, run2 a place read, run3 both with a `catch` around; looped with throws and large nodes.
class V { x: number; pad: number[] = []; constructor(x: number) { this.x = x; for (let k = 0; k < 300; k++) this.pad.push(k); } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
class K { n: N = mk(1); swapIn(): this { this.n = mk(8); return this; } }
function g(k: K, p: N): N { return p; }
@noinline function mayThrow(i: number): number { if (i % 3 == 0) throw "x"; return i % 7; }
function f(lent: N): number { return lent.v.x + lent.v.pad.length; }
function run1(i: number): number {
    let s = 0; const k = new K(); const n: N = g(k, k.n); k.swapIn();
    try { s += mayThrow(i); } finally { s += f(n); }
    return s;
}
function run2(i: number): number {
    let s = 0; const k = new K(); const v = k.n; k.swapIn();
    try { s += mayThrow(i); } finally { s += f(v); }
    return s;
}
function run3(i: number): number {
    let s = 0; const k = new K(); const n: N = g(k, k.n); k.swapIn();
    try { try { s += mayThrow(i); } finally { s += f(n); } } catch (e) { s += 2; }
    return s;
}
function main() {
    let t = 0;
    for (let i = 0; i < 10000; i++) {
        try { t += run1(i); } catch (e) { t += 1000; }
        try { t += run2(i); } catch (e) { t += 100; }
        t += run3(i);
    }
    print(t);
}
