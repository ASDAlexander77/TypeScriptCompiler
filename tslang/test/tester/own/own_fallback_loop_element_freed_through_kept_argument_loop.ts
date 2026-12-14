// -mm=own --own-fallback=count (#1375): a local given to a callee that keeps it (plain own moves it there), then used
// again (the flag counts that use after the move), is shared with where the callee kept it: a global array, a holder the
// callee returns, an object, an object literal or an array a closure of the callee holds. A for-of over the local's
// array while a call reaches the object through that place and empties the array: the loop's element is counted, as rc
// keeps it (it was borrowed and freed under it: crash). Same output as rc.
class W { x: number; constructor(x: number) { this.x = x; } }
class N { w: W; constructor(x: number) { this.w = new W(x); } }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(777)); } }
type KF = () => number;
class K {
    arr: N[] = [new N(2), new N(3)];
    cb: Shared<KF> | null = null;
    run(): number { const f = this.cb; if (f) { return f.value(); } return 0; }
    drain(): number { this.arr.length = 0; this.arr.push(new N(5)); this.arr.push(new N(6)); churn(); return 1; }
}
const keepK: K[] = [];
function keepIt(k: K): void { keepK.push(k); }
function drainKept(): number { let r = 0; for (const k of keepK) r += k.drain(); return r; }
class Holder { k: K; constructor(k: K) { this.k = k; } go(): number { return this.k.drain(); } }
function mkHolder(k: K): Holder { return new Holder(k); }
class Slot { k: K | null = null; }
function mkSlot(k: K): KF { const h = new Slot(); h.k = k; return (): number => { const q = h.k; return q ? q.drain() : 0; }; }
function mkLiteral(k: K): KF { const o = { k: k }; return (): number => o.k.drain(); }
function mkArray(k: K): KF { const arr = [k]; return (): number => arr[0].drain(); }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k12 = new K();
        const k1 = new K();
        keepIt(k1);
        for (const x of k1.arr) { drainKept(); s += x.w.x; }
        keepK.length = 0;
        const k2 = new K();
        const hh = mkHolder(k2);
        k12.cb = new Shared<KF>((): number => hh.go());
        for (const x of k2.arr) { k12.run(); s += x.w.x; }
        const k3 = new K();
        k12.cb = new Shared<KF>(mkSlot(k3));
        for (const x of k3.arr) { k12.run(); s += x.w.x; }
        const k4 = new K();
        k12.cb = new Shared<KF>(mkLiteral(k4));
        for (const x of k4.arr) { k12.run(); s += x.w.x; }
        const k5 = new K();
        k12.cb = new Shared<KF>(mkArray(k5));
        for (const x of k5.arr) { k12.run(); s += x.w.x; }
    }
    print(s);
}
