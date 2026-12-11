// -mm=own: a closure over a const holding an upcast object (`const k: K = new KS()`) is checked as one over
// any named const: moved into `c14` and released by `c14 = ...`, its box may not be called through `c13()`
// after - the error `new K()` already gets. It was taken for a box owning a value made for it, left
// unchecked, and read the freed box (mm_fuzz --deep --own-fallback, seed 1235187r).
class V { constructor(public x: number) {} }
class K { v: V = new V(2); first(): V { return this.v; } }
class KS extends K {}
function churn() { const hold: V[] = []; for (let i = 0; i < 64; i++) { hold.push(new V(777)); } }
function main() {
    const k: K = new KS();
    const c13 = (): number => k.first().x;
    let c14: () => number = c13;
    c14 = (): number => 5;
    churn();
    print("c4", c13(), c14());
}
