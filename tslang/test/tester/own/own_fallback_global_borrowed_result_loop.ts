// -mm=own --own-fallback=count: a global's initializer holding the result of a call that borrows its argument (a field): the
// global is given a count of its own, as under rc; the field, overwritten again and again, gives back only its count. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class N { constructor(public c: V) {} }
const n = new N(new V(4));
function child(m: N) { return m.c; }
const c = child(n);
function main() { let t = 0; for (let i = 0; i < 30000; i++) { n.c = new V(i); t += c.x + n.c.x; } print(t); }
