// -mm=own: a global's initializer gives a new object to a function that keeps it for good, then the program overwrites
// the kept object's field again and again: the object stays (immortal), each value given to the field is freed (#1273).
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class N { constructor(public c: V) {} }
const keep: N[] = [];
function g(m: N) { keep.push(m); return 1; }
const z = g(new N(new V(4)));
function main() { let t = 0; for (let i = 0; i < 30000; i++) { keep[0].c = new V(i); t += keep[0].c.x + z; } print(t); }
