// -mm=own --own-fallback=count: a `let` destructured from an array's element (`let [a] = pair`) and returned is counted, as
// under rc: the array gives back only its own count of the element. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
function first(i: number) { let pair = [new V(i), new V(i + 1)]; let [a] = pair; return a; }
function main() { let t: number = 0; for (let i = 0; i < 30000; i++) { const a = first(i); t += a ? a.x + a.a.length : 0; } print(t); }
