// -mm=own --own-fallback=count: #1285's program, looped: a `let` declared from a call handing back a held read
// (`let n5 = g2((G = mk(3), HG.n))`), stored into the global after the global was given a new value inside the call's
// argument, beside an interface literal holding an element of the global's old array. The `let` takes a count of its
// own after the call (#1283/#1285: a double free, after a few rounds a crash)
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
let s = 0;
for (let i = 0; i < 200000; i++) {
    let iy4: IY = { v: G.items[0], items: [mv(3)] };
    iy4.items[0] = mv(2);
    let n5: N = g2((G = mk(3), HG.n));
    G = n5;
    s += G.v.x + iy4.v.x + iy4.items[0].x;
}
print(s);
