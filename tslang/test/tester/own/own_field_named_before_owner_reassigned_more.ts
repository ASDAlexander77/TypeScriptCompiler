// -mm=own (#1397, #1398, #1399): a field named through the object a local owns, the local given another value before
// the store - the object kept until the store, then released, as in own_field_named_before_owner_reassigned.ts (#1391):
//  - in a branch of the right side (`c ? (p = mkK()) : null`, `p ??= mkK()`): the field is stored in a block after it
//    (#1397) - and a compound assignment, whose field is read before the branch as well (`p.s += (c ? (p = mkK())
//    : null, ..)`);
//  - a field a base class declares (`p.v` of a `KS`), named through the base's storage (#1398; rc crashed too);
//  - by a closure the right side calls (`p.v = (r(), ..)`), the local captured (#1399; rc crashed too).
// Same output as rc and node.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class K { v: V = new V(1); u: V = new V(2); }
class KS extends K { z: V; constructor() { super(); this.z = new V(9); } }
@noinline function mkK(): K { return new K(); }
let ctr = 0;
class KC { v: V = new V(1); s: string; constructor() { this.s = "ab" + ctr; ctr = (ctr + 1) % 10; } }
@noinline function mkKC(): KC { return new KC(); }
@noinline function mkKS(): KS { return new KS(); }
function churn() { const hold: K[] = []; for (let i = 0; i < 64; i++) { hold.push(new K()); } }
function inBranch(i: number): number {
    let p = mkK();
    p.v = ((i % 2 == 0) ? (p = mkK()) : null, churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x;
}
function compoundInBranch(i: number): number {
    let p = mkKC();
    p.s += ((i % 2 == 0) ? (p = mkKC()) : null, churn(), "cd");
    churn();
    return p.s.length + p.v.x;
}
function nullish(i: number): number {
    let p: K | null = mkK();
    if (i % 2 == 0) {
        p.v = (p = null, p ??= mkK(), churn(), new V(5));
    }
    churn();
    return p.v.x + p.u.w.x;
}
function inherited(): number {
    let p = mkKS();
    p.v = (p = mkKS(), churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x + p.z.w.x;
}
function byClosure(): number {
    let p = mkK();
    const r = () => { p = mkK(); return 0; };
    p.v = (r(), churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x;
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += inBranch(i) + compoundInBranch(i) + nullish(i) + inherited() + byClosure();
    }
    print(s);
}
