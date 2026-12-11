// -mm=own --own-fallback=count: two implementations of an interface disagree (one returns its argument, one a new value);
// the one returning its argument keeps rc's retain for the return, so every caller owns the result. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
interface Getter { get(v: V): V; }
class GA implements Getter { get(v: V): V { return v; } }
class GB implements Getter { get(v: V): V { return new V(v.x + 1); } }
function main() { const gs: Getter[] = [new GA(), new GB()]; let t = 0; for (let i = 0; i < 15000; i++) { for (const g of gs) { const a = new V(i); const b = g.get(a); t += b.x + a.x; } } print(t); }
