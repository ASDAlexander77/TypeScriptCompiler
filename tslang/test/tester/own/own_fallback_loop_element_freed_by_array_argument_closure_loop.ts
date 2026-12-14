// -mm=own --own-fallback=count (#1379): a for-of over a local's array while a closure a helper made over an array of the
// local (`mk([k])`, a rest parameter's array, a spread `mk(...[k])`, which is copied into a new array by pushes, a local
// array assigned or stored into, a callee capturing an element of it) empties it. The array is not the caller's
// borrowing array, and the local under it, given to the call through it, counts as captured: the loop's element is
// counted, as rc keeps it. Same output as rc.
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
function mkArr(ks: K[]): KF { return (): number => ks[0].drain(); }
function mkRest(...ks: K[]): KF { return (): number => ks[0].drain(); }
function mkElem(ks: K[]): KF { const k = ks[0]; return (): number => k.drain(); }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k12 = new K();
        const k1 = new K();
        k12.cb = new Shared<KF>(mkArr([k1]));
        for (const x of k1.arr) { k12.run(); s += x.w.x; }
        const k2 = new K();
        k12.cb = new Shared<KF>(mkRest(k2));
        for (const x of k2.arr) { k12.run(); s += x.w.x; }
        const k3 = new K();
        k12.cb = new Shared<KF>(mkRest(...[k3]));
        for (const x of k3.arr) { k12.run(); s += x.w.x; }
        const k4 = new K();
        let ks4: K[] = [];
        ks4 = [k4];
        k12.cb = new Shared<KF>(mkArr(ks4));
        for (const x of k4.arr) { k12.run(); s += x.w.x; }
        const k5 = new K();
        const ks5: K[] = [k12];
        ks5[0] = k5;
        k12.cb = new Shared<KF>(mkArr(ks5));
        for (const x of k5.arr) { k12.run(); s += x.w.x; }
        const k6 = new K();
        k12.cb = new Shared<KF>(mkElem([k6]));
        for (const x of k6.arr) { k12.run(); s += x.w.x; }
    }
    print(s);
}
