// rc (#1423): a generator calling a method on what it captured (`yield k.get()`, `k.add()`) held that value from its
// `next`'s entry - where the captured values are read - to the call: the hold was taken on every step and given back
// only on the step that makes the call, so each finished generator leaked what it captured (a K and all it holds).
// The hold starts at the read only where each path from the read reaches the call. Checked by memory (peak.py) and by
// the IR test (the hold right before the call).
class N { v: number[] = []; constructor() { for (let q = 0; q < 64; q++) this.v.push(q); } }
class K {
    arr: N[] = [new N(), new N()];
    get(): number { return this.arr.length; }
    add(): number { this.arr.push(new N()); return 1; }
}
function* reads(k: K) { yield k.get(); }
function* adds(k: K) { k.add(); yield k.get(); yield k.add(); }
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        const k = new K();
        for (const v of reads(k)) s += v;
        for (const v of adds(k)) s += v;
    }
    print(s);
}
