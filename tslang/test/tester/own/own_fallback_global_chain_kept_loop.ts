// -mm=own --own-fallback=count: a global's initializer holding the result of a chain on another global (`add` returns `this`
// and keeps its argument): the global is counted, and the argument is still moved into the call. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class Bag { items: V[] = []; add(v: V): this { this.items.push(v); if (this.items.length > 4) this.items.shift(); return this; } }
const SHARED = new Bag();
const ALIAS = SHARED.add(new V(1));
function main() { let t = 0; for (let i = 0; i < 30000; i++) { ALIAS.add(new V(i)); t += SHARED.items.length + ALIAS.items[0].x; } print(t); }
