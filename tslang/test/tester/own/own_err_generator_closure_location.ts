// -mm=own (#1386): a closure yielded by a generator, refused (it captures the generator's parameter): the error points
// at the yield, not past the end of the file (the yield's result literal took its span from a position read back
// from its location, which fell past the end).
class W { x: number; constructor(x: number) { this.x = x; } }
class N { w: W; constructor(x: number) { this.w = new W(x); } }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(777)); } }
class K { w: W = new W(2); }
type KF = () => number;
function* gen(ks: K[]) { yield (): number => ks[0].w.x; }
function main() {
    let s: number = 0;
    for (let i = 0; i < 100000; i++) {
        const k = new K();
        for (const f of gen([k])) { churn(); s += f() + k.w.x; }
    }
    print(s);
}
