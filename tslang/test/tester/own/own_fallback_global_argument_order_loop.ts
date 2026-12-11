// -mm=own --own-fallback=count: `run(G, f())` where both `f` and `run` give `G` a new value - the read of `G` is
// counted from where it is read, before `f` runs, to after `run`. Looped with large objects.
class C { v: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.v.push(k); } m() { G = new C(this.x + 1); return this.x + this.v.length; } self() { G = new C(7); return this; } }
let G: C = new C(1);
function f() { G = new C(9); return 1; }
function run(h: C, k: number) { G = new C(2); return h.x + k + h.v.length; }
function main() { let t = 0; for (let i = 0; i < 30000; i++) t += run(G, f()); print(t, G.x); }
