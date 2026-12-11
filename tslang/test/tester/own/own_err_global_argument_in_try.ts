// -mm=own rejects, with --own-fallback=count too: a value read out of a global is lent to a call that replaces the
// global, in a `try`: nothing gives the read's count back on the unwind leg yet, so the error stays.
class C { v: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.v.push(k); } m() { G = new C(this.x + 1); return this.x + this.v.length; } self() { G = new C(7); return this; } }
let G: C = new C(1);
function run(h: C) { G = new C(2); if (h.x > 100000) throw "x"; return h.x + h.v.length; }
function main() { let t = 0; for (let i = 0; i < 30000; i++) { try { t += run(G); } catch (e) { t -= 1; } } print(t, G.x); }
