// -mm=own, found by mm_fuzz.py --classes/--deep after TSLANG 240 counted every form of argument given to the call
// that may free it: each borrow below is counted across the call (or the result that borrows it, after it), and
// each program prints what gc prints.

class W { x: number; constructor(x: number) { this.x = x; } }
class N { v: W; items: W[]; constructor(x: number) { this.v = new W(x); this.items = [new W(x + 1)]; } }
@noinline function mk(i: number): N { return new N(i); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(777)); } }

class H { n: N = mk(1); }

class K {
    arr: N[] = [mk(2), mk(3)];
    @lends("this") at(i: number): N { return this.arr[i % this.arr.length]; }
    self(): this { return this; }
    drain(x: N): number { this.arr.length = 0; this.arr.push(mk(5)); this.arr.push(mk(6)); churn(); return x.v.x; }
}

// an override: a call of `drain` through a K may run either
class KS extends K {
    drain(x: N): number { this.arr = [mk(7)]; churn(); return x.v.x + 100; }
}

// returns its second argument after freeing what it may have been read from
function g(h: H, p: N): N {
    h.n = mk(4);
    churn();
    return p;
}

const HG = new H();
const KG: K = new K();

function main() {
    let s = 0;
    for (let i = 0; i < 3; i++) {
        // the result borrows the counted argument: counted until the result's last use
        const r = g(HG, HG.n);
        churn();
        s += r.v.x;

        // a virtual call through `this` lent back
        const k: K = i % 2 == 0 ? new K() : new KS();
        s += k.self().drain(k.arr[0]);
        s += k.self().drain(k.at(i));

        // a module-level K: each mention a read of its own
        s += KG.drain(KG.at(i + 1));
        s += KG.self().drain(KG.arr[0]);
    }

    print(s);
    assert(s == 261);
    print("done.");
}
