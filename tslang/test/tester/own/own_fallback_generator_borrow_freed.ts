// -mm=own and --own-fallback=count (#1378, #1392): a for-of over a local's array while a generator given the local runs
// - stepped in the loop (`it.next()`: its body empties the array), or keeping the local (`G.push({ k })` in its body,
// or through a call) where a call in the loop reaches it. The element the loop reads was freed: the generator's
// `next` reaches what the call that made it was given, and a parameter kept in the generator's body is the creator's
// keep. (Plain own refuses the keeps; the flag counts them. The stepped generator compiles under both.)
class W { x: number; constructor(x: number) { this.x = x; } }
class N { w: W; constructor(x: number) { this.w = new W(x); } }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(777)); } }
class K {
    arr: N[] = [new N(2), new N(3)];
    drain(): number { this.arr.length = 0; this.arr.push(new N(5)); this.arr.push(new N(6)); churn(); return 1; }
}
function* stepped(k: K) { yield k.drain(); yield k.drain(); yield k.drain(); }
const G: { k: K }[] = [];
function* keeps(k: K) { G.push({ k: k }); yield 1; }
function keepIt(k: K) { G.push({ k: k }); }
function* keepsByCall(k: K) { keepIt(k); yield 1; }
function drainG(): number { let n = 0; for (const o of G) n += o.k.drain(); return n; }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k1 = new K();
        const it = stepped(k1);
        for (const x of k1.arr) { it.next(); s += x.w.x; }
        const k2 = new K();
        const it2 = keeps(k2);
        it2.next();
        for (const x of k2.arr) { drainG(); s += x.w.x; }
        G.length = 0;
        const k3 = new K();
        const it3 = keepsByCall(k3);
        it3.next();
        for (const x of k3.arr) { drainG(); s += x.w.x; }
        G.length = 0;
    }
    print(s);
}
