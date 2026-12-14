// -mm=own (#1390): a `let` declared in a catch or a finally clause is hoisted - a slot made at the function's start,
// with no initializer, given its value by a store where it was declared - so `let k18 = k12` there is an alias of
// `k12`. An element read through it (`k18.arr[0]`) and given to a method of `k12` that replaces the array is borrowed
// across that call from what the call frees: plain own counts the read, as it does for the same `let` outside a try
// (it took the slot for a root of its own and left the read borrowed: crash). The slot stays a root too: the call may
// be made through it (`k18.swapIn(n)`, `swap(k18, n)`), and it owns a fresh value it is given (`let x = new K()`,
// `let x = mkK()`). And the element read through `k12` with the call made through `k18` is counted too: what reads
// `k12` reads the alias (derivedFrom). Same output as rc.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K {
    arr: N[] = [mk(2), mk(3)];
    tag: number = 0;
    swapIn(x: N): number { this.arr = [mk(9), mk(9)]; churn(); this.tag += x.v.x + x.items[0].x; return this.tag; }
}
function mkK(): K { return new K(); }
function swap(k: K, n: N): number { return k.swapIn(n); }
function callViaAlias(): number {
    const k12 = new K();
    try {
    } finally {
        let k18: K = k12;
        const n20 = k18.arr[0];
        k18.swapIn(n20);
    }
    return k12.tag;
}
function readOrigCallAlias(): number {
    const k12 = new K();
    try {
    } finally {
        let k18: K = k12;
        const n20 = k12.arr[0];
        k18.swapIn(n20);
    }
    return k12.tag;
}
function argAlias(): number {
    const k12 = new K();
    try {
    } finally {
        let k18: K = k12;
        const n20 = k18.arr[0];
        swap(k18, n20);
    }
    return k12.tag;
}
function fresh(): number {
    let t = 0;
    try {
    } finally {
        let x = new K();
        const n = x.arr[0];
        t = x.swapIn(n);
    }
    return t;
}
function callResult(): number {
    let t = 0;
    try {
    } finally {
        let x = mkK();
        const n = x.arr[0];
        t = x.swapIn(n);
    }
    return t;
}
function catchFresh(): number {
    let t = 0;
    try {
        throw 1;
    } catch (e) {
        let x = new K();
        const n = x.arr[0];
        t = x.swapIn(n);
    }
    return t;
}
function inFinally(): number {
    const k12 = new K();
    try {
    } finally {
        let k18: K = k12;
        const n20 = k18.arr[0];
        k12.swapIn(n20);
    }
    return k12.tag;
}
function inCatch(): number {
    const k12 = new K();
    try {
        throw 1;
    } catch (e) {
        let k18: K = k12;
        const n20 = k18.arr[0];
        k12.swapIn(n20);
    }
    return k12.tag;
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += inFinally() + inCatch() + callViaAlias() + readOrigCallAlias() + argAlias() + fresh() + callResult() + catchFresh();
    }
    print(s);
}
