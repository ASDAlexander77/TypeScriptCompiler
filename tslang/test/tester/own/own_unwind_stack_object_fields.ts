// rc and -mm=own (#1413): an object made with `new` and kept in the frame (stack promotion) gives back what its fields
// hold where its scope ends (ReleaseContents); an exception out of a call before that left them to no one - the K an
// `H` holds leaked each time the call threw (rc and own). The call's pad gives them back. Not where the object is made
// again in a loop (`reset`) before the call: what it holds then is the last turn's, given back already.
class V { x: number; constructor(x: number) { this.x = x; } }
class K { v: V = new V(1); }
class H { k: K; constructor(k: K) { this.k = k; } }
@noinline function mkK(): K { return new K(); }
@noinline function thr(i: number): number { if (i % 2 == 0) throw new V(9); return 1; }
let first: WeakRef<K> | null = null;
function heldByStackObject(i: number): number {
    const h = new H(mkK());
    first = new WeakRef(h.k);
    thr(i);
    return h.k.v.x;
}
function throwsBeforeMadeAgain(n: number): number {
    let s = 0;
    for (let j = 0; j < 3; j++) {
        if (j == 2) thr(n);
        const h = new H(mkK());
        s += h.k.v.x + j;
        thr(n + j + 1);
    }
    return s;
}
function main() {
    let leaked = 0;
    let sum = 0;
    for (let i = 0; i < 8; i++) {
        try { sum += heldByStackObject(i); } catch (e) { sum += 100; }
        if (first!.deref() !== undefined) leaked++;
    }
    for (let n = 0; n < 2000; n++) {
        try { sum += throwsBeforeMadeAgain(n); } catch (e) { sum += 1; }
    }
    print("leaked " + leaked + " sum " + sum);
}
