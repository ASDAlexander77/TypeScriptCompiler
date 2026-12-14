// -mm=own (#1409): a call that may throw, before an overwrite of an owning local (`p = mkK()`, here in a branch): the
// overwrite's release-and-store made the unwind pass take the local for changed on the way, and the call got no pad -
// an exception out of it leaked the local's object (rc too, by memory). The pad gives back what the local holds when
// the call throws. Checked by a WeakRef to the first object: dead once the exception is caught.
class V { x: number; constructor(x: number) { this.x = x; } }
class K { v: V = new V(1); }
@noinline function mkK(): K { return new K(); }
@noinline function thr(i: number): number { if (i % 2 == 0) throw new V(9); return 1; }
let first: WeakRef<K> | null = null;
function inBranch(i: number): number {
    let p = mkK();
    first = new WeakRef(p);
    thr(i);
    if (i % 4 == 1) p = mkK();
    thr(i + 1);
    return p.v.x;
}
function straight(i: number): number {
    let p = mkK();
    first = new WeakRef(p);
    thr(i);
    p = mkK();
    thr(i + 1);
    return p.v.x;
}
function main() {
    let leaked = 0;
    for (let i = 0; i < 8; i++) {
        try { inBranch(i); } catch (e) { }
        if (first!.deref() !== undefined) leaked++;
        try { straight(i); } catch (e) { }
        if (first!.deref() !== undefined) leaked++;
    }
    print("leaked " + leaked);
}
