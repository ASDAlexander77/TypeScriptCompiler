// -mm=own rejects, with --own-fallback=count too: `h2` moves into `n` on one path and is read after it. Counting `h2`
// keeps none of rc's ops for `n`, a `let` given `x` on the other path, so nothing released `x` (it leaked, looped).
let SEEN = 0;
class Node { name = ""; v: number[] = []; }
class Holder { f: Node = new Node(); g: Node | null = null; }
function churn() { const junk: Node[] = []; for (let i = 0; i < 32; i++) { const c = new Node(); c.name = "zzzzzzzzzzzzzzz" + i; c.v.push(i); junk.push(c); } }
function mk(s: string) { const n = new Node(); n.name = s; for (let k = 0; k < 2000; k++) n.v.push(k); return n; }
function pick(set: boolean, i: number) { const h2 = mk("h2" + i); let n: Node | null; if (set) { const x = mk("x" + i); n = x; } else { n = h2; } churn(); return (n ? n.name.length : 0) + h2.name.length; }
function main() { let t = 0; for (let i = 0; i < 30000; i++) { t += pick(i % 2 == 0, i); } print(t, SEEN); }
