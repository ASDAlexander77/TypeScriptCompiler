// rc and -mm=own: a field named before a loop and used in it (`for (const x of k.arr)`, whose array is named through
// the field at each step), with the owner given another value in the loop. The hold that keeps the object while the
// field is still to be used (#1397) was released in the loop's header - once a turn, held once before the loop - and
// the object was freed under the loop (own and the flag crashed). A release a loop repeats, of a hold made outside it,
// is no hold: none is made.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class N { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K { arr: N[] = [mk(2), mk(3), mk(4), mk(5)]; }
function reassignedOnLastTurn(): number {
    let s = 0;
    let k = new K();
    let n = 0;
    for (const x of k.arr) {
        s += x.v.w.x;
        n++;
        if (n == 4) k = new K();
        churn();
    }
    return s + k.arr[0].v.w.x;
}
function main() {
    let t = 0;
    for (let r = 0; r < 200; r++) {
        t += reassignedOnLastTurn();
    }
    print(t);
}
