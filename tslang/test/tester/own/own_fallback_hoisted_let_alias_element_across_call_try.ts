// -mm=own --own-fallback=count (#1390): the same hoisted `let` alias declared in a try body. Plain own refuses the read
// across the call there, as it does with no alias or a `const` one (the call is an invoke); the flag counts it. Same
// output as rc.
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
function inTry(): number {
    const k12 = new K();
    try {
        let k18: K = k12;
        const n20 = k18.arr[0];
        k12.swapIn(n20);
    } catch (e) {
    }
    return k12.tag;
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += inTry();
    }
    print(s);
}
