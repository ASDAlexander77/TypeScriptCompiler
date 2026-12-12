// -mm=own --own-fallback=count still rejects: `n15` only borrows (TSLANG 56), but it is given what `g11` lends back of a
// temporary (`g11(mk(i + 2), n15)`) besides an element read in the loop. Counted as a list walk (countWalkingLets), its
// group's ops were no walk's and the program crashed (mm_fuzz --own-fallback 1871r; --classes 2000 the same).
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mv(i: number): V { return new V(i); }
let GS: Shared<V> = new Shared<V>(mv(3));
function g11(p12: N, p13: N, p14: boolean): N {
    return p12;
}
function main() {
    let n15: N = g11(mk(4), mk(3), GS.value.w.x > 6);
    for (let i = 0; i < 20; i++) {
        n15 = g11(mk(i + 2), n15, i % 3 == 1);
        let a20: N[] = [mk(9), mk(6)];
        n15 = a20[0];
    }
}
