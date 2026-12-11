// -mm=own --own-fallback=count: a virtual `G.m()` of an override that gives `G` a new value - `this` (the global's old
// value, reached through the virtual call's bound `this`) is counted across the call. Looped with large objects.
class B { v: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.v.push(k); } m() { return 0; } }
class C extends B { m() { G = new C(this.x + 1); return this.x + this.v.length; } }
let G: B = new C(1);
function main() { let t = 0; for (let i = 0; i < 30000; i++) t += G.m(); print(t, G.x); }
