// -mm=own (#1378): a for-of over a local's array while a generator given the local is stepped in the loop
// (`it.next()`: its body empties the array): the element the loop reads was freed. The generator's `next` reaches what
// the call that made it was given.
class W { x: number; constructor(x: number) { this.x = x; } }
class N { w: W; constructor(x: number) { this.w = new W(x); } }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(777)); } }
class K {
    arr: N[] = [new N(2), new N(3)];
    drain(): number { this.arr.length = 0; this.arr.push(new N(5)); this.arr.push(new N(6)); churn(); return 1; }
}
function* stepped(k: K) { yield k.drain(); yield k.drain(); yield k.drain(); }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k1 = new K();
        const it = stepped(k1);
        for (const x of k1.arr) { it.next(); s += x.w.x; }
    }
    print(s);
}
