// rc and -mm=own (#1414): `for (const x of k.arr)` named the array through the place it was in, read again at each step;
// a body that freed the object holding it (`k = new K()`) or replaced the field (`k.replaceArr()`) left the next step
// reading freed memory (own crashed; rc read the new array, where JavaScript iterates the one the loop began with).
// The loop holds the array it began with: rc counts it, own borrows it, checked like any borrow (the element used before
// the body frees the array here; used after, own_fallback_forof_field_array_freed_by_body.ts).
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K {
    arr: N[] = [mk(2), mk(3)];
    replaceArr(i: number): void { this.arr = [mk(i), mk(i + 1)]; churn(); }
}
function ownerReassigned(): number {
    let s = 0;
    let k = new K();
    for (let i = 0; i < 20; i++) {
        for (const x of k.arr) {
            s += x.v.w.x;
            k = new K();
            churn();
        }
    }
    return s;
}
function fieldReplaced(): number {
    let s = 0;
    const k = new K();
    for (let i = 0; i < 20; i++) {
        for (const x of k.arr) {
            s += x.v.w.x;
            k.replaceArr(i + 10);
        }
    }
    return s;
}
function elementOwnerReplaced(): number {
    let s = 0;
    const ks: K[] = [new K()];
    for (let i = 0; i < 20; i++) {
        for (const x of ks[0].arr) {
            s += x.v.w.x;
            ks[0] = new K();
            churn();
        }
    }
    return s;
}
function main() {
    let total = 0;
    for (let r = 0; r < 100; r++) {
        total += ownerReassigned() + fieldReplaced() + elementOwnerReplaced();
    }
    print(total);
}
