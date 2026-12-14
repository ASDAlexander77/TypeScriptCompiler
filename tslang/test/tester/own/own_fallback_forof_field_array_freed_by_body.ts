// rc and --own-fallback=count (#1414): the array a for-of walks, freed by its body - the object holding it given another
// value (`k = new K()`, `ks[0] = new K()`), the field replaced (`k.replaceArr()`), or replaced through another local
// holding the same object (`k2 = k; k2.replaceArr()`) - and the element used after that. The loop holds the array it
// began with (rc counts it, as JavaScript iterates it), and the flag counts the borrow, which a call through the alias
// may free: a local given the object by any of its stores reaches it. Plain own refuses these (the element is used
// after its array may be released; `k` moved inside the loop).
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K {
    arr: N[] = [mk(2), mk(3)];
    replaceArr(i: number): void { this.arr = [mk(i), mk(i + 1)]; churn(); }
}
function ownerReassignedUsedAfter(): number {
    let s = 0;
    let k = new K();
    for (let i = 0; i < 20; i++) {
        for (const x of k.arr) {
            k = new K();
            churn();
            s += x.v.w.x;
        }
    }
    return s;
}
function fieldReplacedUsedAfter(): number {
    let s = 0;
    const k = new K();
    for (let i = 0; i < 20; i++) {
        for (const x of k.arr) {
            k.replaceArr(i + 10);
            s += x.v.w.x;
        }
    }
    return s;
}
function elementOwnerReplacedUsedAfter(): number {
    let s = 0;
    const ks: K[] = [new K()];
    for (let i = 0; i < 20; i++) {
        for (const x of ks[0].arr) {
            ks[0] = new K();
            churn();
            s += x.v.w.x;
        }
    }
    return s;
}
function viaAlias(): number {
    let s = 0;
    const k = new K();
    let k2: K = new K();
    for (let i = 0; i < 20; i++) {
        k2 = k;
        for (const x of k.arr) {
            k2.replaceArr(i + 10);
            s += x.v.w.x;
        }
    }
    return s;
}
function main() {
    let total = 0;
    for (let r = 0; r < 100; r++) {
        total += ownerReassignedUsedAfter() + fieldReplacedUsedAfter() + elementOwnerReplacedUsedAfter() + viaAlias();
    }
    print(total);
}
