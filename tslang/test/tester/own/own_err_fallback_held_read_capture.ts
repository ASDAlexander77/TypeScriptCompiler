// -mm=own --own-fallback=count: a read held until the exit (holdReadUntilExit) and handed on by a `let` declared from
// it (capture): the `let` is not counted, so what it hands the value to got no count of its own - a double free or a read
// of freed memory with the flag (the compiler before too). Such a read is not held: plain own's errors stay.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class K { v: V; constructor(v: V) { this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
let G: N = mk(2);
let KS: K[] = [];
let FS: (() => number)[] = [];
function g1(p3: N, c: boolean): N {
    let v5: V = G.v;
    const vv = v5;
    FS.push(() => vv.x);
    v5 = p3.v;
    return p3;
}
function main() {
    for (let r = 0; r < 3; r++) { G = g1(mk(r), r > 5); churn(); }
    print(G.v.x, G.items[0].x, KS.length > 0 ? KS[0].v.x : -1, FS.length > 0 ? FS[0]() : -1);
}
