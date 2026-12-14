// -mm=own --own-fallback=count (#1373): a for-of over a local's array while a closure a helper made over the local
// (`makeDrainer(k13)`, `regDrainer(k13)` keeping it in a global, `outer(k13)` passing it on) empties the array. The
// helper counts what it captures, and the caller is told so (OWN_CAPTURED_ARGS_ATTR_NAME): the loop's element is counted,
// as rc keeps it (it was borrowed and freed under it: crash). Same output as rc, memory flat.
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
const keepG: KF[] = [];
function runAll(): number { let r = 0; for (const f of keepG) r += f(); return r; }
function makeDrainer(k: K): KF { return (): number => k.drain(); }
function regDrainer(k: K): void { keepG.push((): number => k.drain()); }
function outer(k: K): KF { return makeDrainer(k); }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k12 = new K();
        const k13 = new K();
        k12.cb = new Shared<KF>(makeDrainer(k13));
        for (const x of k13.arr) { k12.run(); s += x.w.x; }
        const k14 = new K();
        regDrainer(k14);
        for (const x of k14.arr) { runAll(); s += x.w.x; }
        keepG.length = 0;
        const k15 = new K();
        k12.cb = new Shared<KF>(outer(k15));
        for (const x of k15.arr) { k12.run(); s += x.w.x; }
        const h = new H();
        k12.cb = new Shared<KF>(makeDrainer(h.k));
        for (const x of h.k.arr) { k12.run(); s += x.w.x; }
    }
    print(s);
}
