// -mm=own --own-fallback=count: fuzz 1663 (#1285). Plain own refuses it; with the flag it runs. 'g2' returns its parameter,
// so 'n5' borrows the read of 'HG.n', which the fallback holds across the call; 'n5' is then stored into the global 'G'
// while 'iy4', an interface literal, holds an element of the global's old array. The `let` declared from the call kept
// rc's releases with no count of its own (own's 'g2' lends its result, rc's gives it a count): a double free. Fixed with
// #1283 (PR #1288): the `let` takes a count of its own right after the call.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(0)); }
interface IY { v: V; items: V[]; }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
let G: N = mk(6);
const HG = new H();
function g2(p3: N): N {
    return p3;
}
for (let i = 0; i < 20; i++) {
    let iy4: IY = { v: G.items[0], items: [mv(3)] };
    iy4.items[0] = mv(2);
    let n5: N = g2((G = mk(3), HG.n));
    G = n5;
}
