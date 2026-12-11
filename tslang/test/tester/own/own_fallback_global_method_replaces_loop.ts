// -mm=own --own-fallback=count: `G.m()` of a method that gives `G` a new value - `this` is the global's old value, counted
// across the call (checkGlobalRead, countFoldedConstRead). Looped with large objects: a wrong count frees `this` or leaks.
class C { v: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.v.push(k); } m() { G = new C(this.x + 1); return this.x + this.v.length; } self() { G = new C(7); return this; } }
let G: C = new C(1);
function main() { let t = 0; for (let i = 0; i < 30000; i++) t += G.m(); print(t, G.x); }
