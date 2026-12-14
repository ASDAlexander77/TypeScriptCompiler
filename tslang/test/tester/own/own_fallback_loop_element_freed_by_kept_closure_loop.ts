// -mm=own --own-fallback=count (#1367): a for-of over an array of a local that a closure captures, the closure kept (in a
// Shared field of another object) and run by a method called in the loop, which empties the array. The flag counts the
// local the closure captures; the call may free the element the loop reads, so the element is counted too, as rc keeps
// it (it was borrowed, and freed under it: crash). Same output as rc, memory flat.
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
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k12 = new K();
        const k13 = new K();
        k12.cb = new Shared<KF>((): number => k13.drain());
        for (const x18 of k13.arr) {
            k12.run();
            s += x18.w.x;
        }
    }
    print(s);
}
