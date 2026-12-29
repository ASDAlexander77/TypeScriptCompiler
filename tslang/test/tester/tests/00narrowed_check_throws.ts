// The check of a field that a test narrowed throws after a call (#2678): what is made in the same expression, or before it,
// and the value it asked about are given back (run by the address sanitizer too)
class D { v = 1; t = "t" + 1; }
class Derived extends D { more = 5; }
class O { base: D = new Derived(); p: D | null = new D(); s: string | number = "s" + 1; }
function make(n: number): string { return "made" + n; }
function take(d: D, v: number): number { return d.v + v; }
function change(o: O) { o.p = null; o.s = 5; o.base = new D(); }
function changeAnd(o: O): string { change(o); return "changed" + 1; }
let caught = 0;
function a(o: O) { if (o.p !== null) { change(o); take(new D(), o.p.v); } }
function b(o: O) { if (o.p !== null) { change(o); const s = make(1) + o.p.t; print(s); } }
function c(o: O) { if (o.p !== null) { const l = [make(1), make(2)]; const d = new D(); change(o); print(l.length + d.v + o.p.v); } }
function d(o: O) { if (typeof o.s === "string") { change(o); const s = make(3) + o.s; print(s); } }
function e(o: O) { if (o.p !== null) { const s = changeAnd(o) + o.p.t; print(s); } }
function f(o: O) { if (o.base instanceof Derived) { change(o); print(o.base.more); } }
function h(o: O) { for (const x of [make(1), make(2)]) { if (o.p !== null) { change(o); print(x + o.p.t); } } }
function run(k: (o: O) => void) { try { k(new O()); } catch (x) { caught++; } }
function main() {
    for (let i = 0; i < 3; i++) { run(a); run(b); run(c); run(d); run(e); run(f); run(h); }
    assert(caught == 21, "each threw");
    print("done.");
}
