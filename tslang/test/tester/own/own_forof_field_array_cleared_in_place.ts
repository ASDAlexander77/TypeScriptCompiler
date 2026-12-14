// rc, gc and -mm=own (#1418): a for-of over a field's array whose body clears that array in place through a call
// (`this.arr.length = 0; this.arr.push(..)`): the elements are freed under the loop, and the element read after the
// call must be held. The loop holds the array in a local of its own (#1414); own follows that local to the field it
// was read from, so a call that clears or replaces the field is seen to free the element (own crashed). gc walks the
// array the loop began with too (it read the field again at each step, unlike JavaScript and the other models).
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } get(): number { return this.x; } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K {
    arr: N[] = [mk(2), mk(3)];
    refill(i: number): void { this.arr.length = 0; this.arr.push(mk(i)); this.arr.push(mk(i + 1)); churn(); }
    replace(i: number): void { this.arr = [mk(i), mk(i + 1)]; churn(); }
}
function clearedInPlace(): number {
    let s = 0;
    const k = new K();
    for (const x of k.arr) {
        k.refill(5);
        s += x.v.get();
    }
    return s;
}
function replaced(): number {
    let s = 0;
    const k = new K();
    for (const x of k.arr) {
        k.replace(7);
        s += x.v.w.x;
    }
    return s;
}
function main() {
    let total = 0;
    for (let r = 0; r < 100; r++) {
        total += clearedInPlace() * 1000 + replaced();
    }
    print(total);
}
