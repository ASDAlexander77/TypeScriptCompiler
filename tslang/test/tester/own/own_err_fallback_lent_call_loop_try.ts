// -mm=own refuses this, with --own-fallback=count too (#1303): own_err_fallback_lent_call_loop's shape with the call in
// a `try` (an invoke, its block's end): the call runs on every turn of the loop, the read once.
class V { pad: number[] = []; constructor(public x: number) { for (let k = 0; k < 30; k++) this.pad.push(k); } get(): number { return this.x; } }
class N { constructor(public v: V) {} }
@noinline function mk(i: number): N { return new N(new V(i)); }
function main() {
    let s: number = 0;
    let n = mk(7);
    const v = n.v;
    for (let i = 0; i < 2; i++) {
        n = mk(i + 2);
        for (let j = 0; j < 3; j++) { try { s += v.get(); } catch (e) { s += 1; } }
    }
    print(s, v.x);
}
