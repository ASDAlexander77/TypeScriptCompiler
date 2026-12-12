// -mm=own: a global's initializer gives a field of another global to a function that keeps it for good: it is neither
// made there nor immortal, and the field is assigned later (the kept object would be freed) - refused, as in a function (#1273).
class V { constructor(public x: number) {} }
class N { constructor(public c: V) {} }
const keep: N[] = [];
function g(m: N) { keep.push(m); return 1; }
class H { n = new N(new V(4)); }
const h = new H();
const z = g(h.n);
function main() { h.n = new N(new V(5)); const o: N[] = []; for (let i = 0; i < 64; i++) o.push(new N(new V(777))); print(keep[0].c.x, z, o.length); }
