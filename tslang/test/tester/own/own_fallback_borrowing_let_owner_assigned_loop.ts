// -mm=own --own-fallback=count: a `let` that borrows a local's value (`b = r`), used after the local is given a new value: the
// `let` is counted, holding a count of its own as under rc (countWalkingLets). Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
function main() { let t = 0; for (let i = 0; i < 30000; i++) { let q = new V(i); let r = new V(i + 1); let b = q; b = r; r = new V(i + 2); t += b.x + q.x + r.x; } print(t); }
