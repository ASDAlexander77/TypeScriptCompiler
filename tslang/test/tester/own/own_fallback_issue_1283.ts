// -mm=own --own-fallback=count: fuzz 1586r (#1283). Plain own refuses it; with the flag it runs. 'g10' returns its first
// parameter, so 'n16' borrows the read of 'HG.n', which the fallback holds (counts) across the call. The call itself was
// not held - its result was taken as counted with that read - and the `let` declared from it kept rc's release where it
// ends (a captured one's cell's), with no count for it: own's 'g10' lends its result, rc's gives it a count. The
// `let`'s release freed the object the hold still had, and the hold's release in the next round freed it again.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; a: number[]; constructor(x: number) { this.x = x; this.w = new W(x); this.a = [x]; } get(): number { return this.x; } }
class N { v: V; items: V[]; constructor(v: V) { this.items = [new V(v.x)]; this.v = v; } }
class H { n: N = new N(new V(0)); }
@noinline function mk(i: number): N { return new N(new V(i)); }
const HG = new H();
function g10(p11: N, p12: N, p13: boolean): N {
    return p11;
}
for (let i = 0; i < 300; i++) {
    if (HG.n.v.x > 7) {
    } else {
        let n16: N = g10(HG.n, (HG.n = mk(5), HG.n), i % 3 == 1);
        const c17 = (): number => n16.v.get();
    }
}
