// --own-fallback=count (#1395): an element read in a try body inside a loop, given to a method that replaces the array it
// came from, is counted, as it is in a try outside a loop: the call in the try (an invoke) ends its block, and was
// taken as carrying the read into the next round.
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
function g(): number {
    const k12 = new K();
    for (let j = 0; j < 3; j++) {
        try {
            const n = k12.arr[0];
            k12.swapIn(n);
        } catch (e) {
        }
    }
    return k12.tag;
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += g();
    }
    print(s);
}

