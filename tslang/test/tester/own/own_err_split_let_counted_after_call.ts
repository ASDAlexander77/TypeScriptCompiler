// -mm=own rejects (#1314, mm_fuzz --classes --own-fallback 2541): `n8` borrows `HG.n`, is read after a call that may free an
// `N` (`k6.resetN`), then given a fresh value. The dry run's repair splits it (its fresh values into a holder); #1308's
// repair of the `let`s only the probe run sees counted it too, so the holder's value was released twice and `HG.n`'s
// count never given back: a crash, under plain own and with the flag. It is left split, and refused as before #1308.
class V { x: number; a: number[]; constructor(x: number) { this.x = x; this.a = [x]; } }
class N { v: V; constructor(v: V) { this.v = v; } }
class H { n: N = new N(new V(0)); resetN(i: number): void { this.n = mk(i); churn(); } }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
// (`k6` is an `H` as `HG` is: a field of a class apart is another place, and no borrow of `HG.n` ends there, #2582)
const HG = new H();
const k6 = new H();
for (let i = 0; i < 2; i++) { let n8: N = HG.n; k6.resetN(i + 3); if (n8.v.a[0] > 3) { } n8 = mk(i + 4); }
print("done", HG.n.v.x);
