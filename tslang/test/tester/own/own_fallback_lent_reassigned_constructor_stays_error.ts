// -mm=own --own-fallback=count: a `let` given to a constructor and given a new value before the call takes it stays an error
// (counted, the new value was lost: the object kept the old one and the `let` went on holding it).
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class W { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(7777); } }
class C { constructor(public v: V, z: number) {} }
function main() { for (let i = 0; i < 3; i++) { let n = new V(i * 10); const c = new C(n, (n = new V(i * 10 + 1), 0)); for (let j = 0; j < 4; j++) { const w = new W(j); } print(c.v.x, c.v.a[1999], n.x, n.a[1999], c.v === n); } }
