// -mm=own --own-fallback=count (#1379): an array literal of a caller's values given to a callee whose closure captures
// the array (`mk([k])`, a rest parameter's array, a spread). The flag counts that capture in the callee, so the array
// outlives the call: it is not the caller's borrowing array (spec 49) given back without its elements after the call,
// but a plain array that owns them (it was freed shallowly while the closure kept it, and its elements freed twice).
class W { x: number; constructor(x: number) { this.x = x; } }
class N { w: W; constructor(x: number) { this.w = new W(x); } }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(777)); } }
class K { w: W = new W(2); }
type KF = () => number;
function mkArr(ks: K[]): KF { return (): number => ks[0].w.x; }
function mkRest(...ks: K[]): KF { return (): number => ks[0].w.x + ks.length; }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k1 = new K();
        const f1 = mkArr([k1]);
        churn();
        s += f1() + k1.w.x;
        const k2 = new K();
        const k3 = new K();
        const f2 = mkRest(k2, k3);
        churn();
        s += f2() + k2.w.x + k3.w.x;
        const k4 = new K();
        const f3 = mkRest(...[k4]);
        churn();
        s += f3() + k4.w.x;
    }
    print(s);
}
