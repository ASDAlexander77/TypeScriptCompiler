// -mm=own --own-fallback=count (#1320, mm_fuzz 3032r, 3328r): in a `try`, a call's result its callee lends
// (`k.first()`) is given to a call that keeps its parameter (`k.setN(..)`). Both calls are invokes. The result gets a
// lent count for rc's release of it after the call; the kept parameter takes a count of its own. The lent count sits at
// the top of the invoke's normal block, right before the keeping call, and was taken for the keeper's: no count went
// into `n`, and rc's release freed `arr[0]` while the array held it. Run1 is the fuzz shape, run2 lends through
// `@lends("this")` an element read by index, run3 throws out of the `try` every third round, with a `catch`.
class V { x: number; pad: number[] = []; constructor(x: number) { this.x = x; for (let k = 0; k < 200; k++) this.pad.push(k); } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mayThrow(i: number): number { if (i % 3 == 0) throw "x"; return i % 5; }
function churn() { const hold: N[] = []; for (let i = 0; i < 16; i++) { hold.push(new N(new V(777))); } }
class K {
    n: N = mk(1);
    arr: N[] = [mk(2), mk(3)];
    first(): N { return this.arr[0]; }
    @lends("this") at(i: number): N { return this.arr[i % 2]; }
    setN(x: N): void { this.n = x; }
}
function run1(): number {
    const k = new K();
    for (let i = 0; i < 3; i++) {
        try {
            k.setN(k.first());
        } finally {
        }
    }
    churn();
    return k.n.v.x + k.arr[0].v.x;
}
function run2(): number {
    const k = new K();
    const k2 = new K();
    for (let i = 0; i < 4; i++) {
        try {
            k.setN(k2.at(i));
        } finally {
        }
    }
    churn();
    return k.n.v.x + k2.arr[1].v.x;
}
function run3(i: number): number {
    const k = new K();
    let s = 0;
    try {
        try {
            k.setN(k.first());
            s += mayThrow(i);
            k.setN(k.first());
        } finally {
            s += k.n.v.x;
        }
    } catch (e) {
        s += 10;
    }
    churn();
    return s + k.arr[0].v.x;
}
function main() {
    let t = 0;
    for (let i = 0; i < 3000; i++) {
        t += run1();
        t += run2();
        t += run3(i);
    }
    print(t);
}
