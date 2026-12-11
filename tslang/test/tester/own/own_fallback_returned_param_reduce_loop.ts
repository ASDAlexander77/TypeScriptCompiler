// -mm=own --own-fallback=count: a callback that returns its accumulator, reached through `reduce`, cannot tell its callers
// the result borrows it; rc's retain of it for the return is kept (counted), so the caller owns what it is given. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
function first(acc: V, v: V) { return acc; }
function main() { let t = 0; for (let i = 0; i < 30000; i++) { const xs = [new V(1), new V(2)]; const r = xs.reduce(first, new V(i)); t += r.x; } print(t); }
