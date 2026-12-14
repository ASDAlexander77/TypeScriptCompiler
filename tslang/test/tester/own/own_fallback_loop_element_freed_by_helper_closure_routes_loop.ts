// -mm=own --own-fallback=count (#1373, review of #1377): more ways a helper's closure comes to share a caller's object
// whose array a for-of reads: an array element given to the helper, a field of a parameter passed on (`outer(h)`
// calls `mkOne(h.k)`), a parameter read back out of a call whose result borrows it (`id(k)`), a constructor, a callback (and its shifted parameters), a closure kept in a field. The loop's element is
// counted, as rc keeps it. Same output as rc. (An array literal or rest argument the closure captures is #1379.)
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
class H { k: K = new K(); }
function mkOne(k: K): KF { return (): number => k.drain(); }
function outer(h: H): KF { return mkOne(h.k); }
function id(k: K): K { return k; }
function mkId(k: K): KF { const kk = id(k); return (): number => kk.drain(); }
class Drainer { f: KF; constructor(k: K) { this.f = (): number => k.drain(); } }
function withCb(cb: (k: K) => KF, k: K): KF { return cb(k); }
function apply2(f: (a: K, k: K) => KF, a: K, k: K): KF { return f(a, k); }
function plain(a: K, k: K): KF { return (): number => k.drain(); }
function reg(t: K, k: K): void { t.cb = new Shared<KF>((): number => k.drain()); }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k12 = new K();
        const k1 = new K();
        const ks: K[] = [k1];
        k12.cb = new Shared<KF>(mkOne(ks[0]));
        for (const x of ks[0].arr) { k12.run(); s += x.w.x; }
        const h = new H();
        k12.cb = new Shared<KF>(outer(h));
        for (const x of h.k.arr) { k12.run(); s += x.w.x; }
        const k5 = new K();
        k12.cb = new Shared<KF>(mkId(k5));
        for (const x of k5.arr) { k12.run(); s += x.w.x; }
        const k6 = new K();
        const d = new Drainer(k6);
        k12.cb = new Shared<KF>(d.f);
        for (const x of k6.arr) { k12.run(); s += x.w.x; }
        const k7 = new K();
        k12.cb = new Shared<KF>(withCb((k: K): KF => (): number => k.drain(), k7));
        for (const x of k7.arr) { k12.run(); s += x.w.x; }
        const k8 = new K();
        k12.cb = new Shared<KF>(apply2(plain, k12, k8));
        for (const x of k8.arr) { k12.run(); s += x.w.x; }
        const k9 = new K();
        reg(k12, k9);
        for (const x of k9.arr) { k12.run(); s += x.w.x; }
    }
    print(s);
}
