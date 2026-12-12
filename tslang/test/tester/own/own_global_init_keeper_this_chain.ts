// -mm=own: a global's initializer chain on a new object whose method keeps `this` for good (pushed into an append-only
// global) and returns it: the object is made immortal there and the global holds it, as main did before #1273's fix.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class N { constructor(public c: V) {} }
const bags: Bag[] = [];
class Bag { v = new V(4); add(x: number): this { bags.push(this); return this; } }
const b = new Bag().add(1);
function main() { const o: Bag[] = []; for (let i = 0; i < 64; i++) o.push(new Bag()); for (const q of o) q.v.x = 777; print(bags[0].v.x, b.v.x, bags.length); }
