// -mm=own --own-fallback=count: a `let` given to a call that keeps it, and given a new value before the call takes it: the
// `let` is counted, and the value read is given its count right after the read (rc's retain there) - the one the callee keeps. Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class K { kept: V[] = []; }
@noinline function f(k: K, p: V, z: number) { k.kept.push(p); if (k.kept.length > 4) k.kept.shift(); return p.x + z; }
function main() { const k = new K(); let t = 0; for (let i = 0; i < 30000; i++) { let n = new V(i); t += f(k, n, (n = new V(i + 1), 0)) + n.x; } print(t, k.kept.length); }
