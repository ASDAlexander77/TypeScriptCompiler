// -mm=own: a global's initializer gives a new object to a function that keeps it for good (pushed into an append-only
// global array): the call makes it immortal, as a call in a function does - the initializer's release skips it (#1273).
class V { constructor(public x: number) {} }
class N { constructor(public c: V) {} }
const keep: N[] = [];
function g(m: N) { keep.push(m); return 1; }
const z = g(new N(new V(4)));
function main() {
    const other: N[] = [];
    for (let i = 0; i < 64; i++) other.push(new N(new V(777)));
    print(keep[0].c.x, z, other.length);
}
