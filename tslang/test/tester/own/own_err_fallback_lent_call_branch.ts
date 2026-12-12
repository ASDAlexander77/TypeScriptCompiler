// -mm=own refuses this, with --own-fallback=count too (#1303): `v` borrows `n.v`, `n` is given a new value, and `v` is
// lent to a call on some turns only. The flag's count for the call - taken right after the read, given back after the
// call - was kept on the turns without the call: one object leaked on each (40000 turns, 300 numbers an object: 105.8 MB against rc's 43.8 MB).
class V { pad: number[] = []; constructor(public x: number) { for (let k = 0; k < 30; k++) this.pad.push(k); } get(): number { return this.x; } }
class N { constructor(public v: V) {} }
@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function look(v: V, z: number): number { return v.x + z; }
function main() {
    let s: number = 0;
    for (let i = 0; i < 400; i++) {
        let n = mk(i);
        const v = n.v;
        n = mk(i + 1);
        if (i % 2 == 0) s += look(v, 0);
        s += n.v.x;
    }
    print(s);
}
