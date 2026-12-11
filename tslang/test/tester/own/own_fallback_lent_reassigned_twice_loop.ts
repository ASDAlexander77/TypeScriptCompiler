// -mm=own --own-fallback=count: the same `let` given to a call twice (two kept parameters) and given a new value before the call
// takes it: each read is given its own count right after it, each kept by the callee. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class K { kept: V[] = []; }
@noinline function f2(k: K, p: V, q: V, z: number) { k.kept.push(p); k.kept.push(q); while (k.kept.length > 4) k.kept.shift(); return p.x + q.x + z; }
function main() { const k = new K(); let t = 0; for (let i = 0; i < 30000; i++) { let n = new V(i); t += f2(k, n, n, (n = new V(i + 1), 0)) + n.x; } print(t, k.kept.length); }
