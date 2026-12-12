// -mm=own --own-fallback=count: the same, the borrowing `let` then kept in an array (a bounded queue). Looped.
class V { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class H { kept: V[] = []; }
function main() { const h = new H(); let t = 0; for (let i = 0; i < 30000; i++) { let q = new V(i); let r = new V(i + 1); let b = q; b = r; r = new V(i + 2); h.kept.push(b); if (h.kept.length > 4) h.kept.shift(); t += b.x + r.x; } print(t, h.kept.length); }
