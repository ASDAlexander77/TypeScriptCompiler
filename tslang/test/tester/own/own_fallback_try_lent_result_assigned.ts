// -mm=own --own-fallback=count (#1326, mm_fuzz 3260r): in a `try`, a `let` is given the result of a call that hands
// back its argument itself (`g2(p3) { return p3; }`) - here a global's field just assigned and read back, held until the
// function exits. rc's callee gives the result a count for the `let`'s releases; own's lends it. Outside a `try`
// addLentResultCounts takes that count right after the call; an invoke was passed over, so the `let`'s release spent
// the hold's count and the hold's release freed `HG.n` while `HG` held it. Run1 is the fuzz shape, run2 declares the
// `let` from the call, run3 throws after the store every third round, with a `catch`. (The fuzz program's second
// argument, an object literal for an interface parameter, is a class value here: that literal leaks under plain own too.)
class V { x: number; pad: number[] = []; constructor(x: number) { this.x = x; for (let k = 0; k < 200; k++) this.pad.push(k); } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(0)); }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
@noinline function mayThrow(i: number): number { if (i % 3 == 0) throw "x"; return i % 5; }
function churn() { const hold: N[] = []; for (let i = 0; i < 16; i++) { hold.push(new N(new V(777))); } }
const HG = new H();
const GA: N[] = [mk(6)];
function g2(p3: N, p4: V): N {
    return p3;
}
function run1(): number {
    let acc: number = 0;
    try {
        let n12: N = mk(1);
        n12 = g2((HG.n = mk(9), HG.n), mv(2));
        acc += n12.v.x;
    } finally {
    }
    return acc + GA[0].v.x;
}
function run2(): number {
    let acc: number = 0;
    try {
        let n12 = g2((HG.n = mk(4), HG.n), mv(2));
        acc += n12.v.x;
    } finally {
    }
    return acc + HG.n.v.x;
}
function run3(i: number): number {
    let acc: number = 0;
    try {
        try {
            let n12: N = mk(1);
            n12 = g2((HG.n = mk(3), HG.n), mv(2));
            acc += mayThrow(i);
            acc += n12.v.x;
        } finally {
            acc += 1;
        }
    } catch (e) {
        acc += 10;
    }
    return acc + HG.n.v.x;
}
function main() {
    let t = 0;
    for (let i = 0; i < 3000; i++) {
        t += run1();
        t += run2();
        t += run3(i);
        churn();
    }
    print(t);
}

