// rc and -mm=own (#1405, #1406, #1407, #1408): a field named through an object, the object given up before the store -
// kept until the store, then released, as in own_field_named_before_owner_reassigned_more.ts:
//  - `p.v ??= (p = mkK(), ..)`: the store in the branch `??=` makes (#1405; rc crashed);
//  - in the closure that captured `p`, through the capture box (#1406);
//  - a field seen through an interface, and one of an object literal (#1407);
//  - `p.v.w = (p.v = new V(1), ..)`: the object the field is in replaced in its own field, not the local (#1408; rc
//    crashed) - and the field `v` a base class declares (`q.v.w = (q.v = new V(3), ..)` of a `KD`);
//  - an optional field of an interface (`v?: V`), stored through the place its write takes after the right side;
//  - `q.v ??= (q = mkIN(), ..)` through an interface.
// Same output as node.
class W { x: number; constructor(x: number) { this.x = x; } }
class V { x: number; w: W; constructor(x: number) { this.x = x; this.w = new W(x); } }
class K { v: V = new V(1); u: V = new V(2); }
class KN { v: V | null = null; u: V = new V(2); }
interface IK { v: V; u: V; }
class KD extends K { z: V; constructor() { super(); this.z = new V(9); } }
interface IO { v?: V; u: V; }
class KO { v?: V = new V(1); u: V = new V(2); }
interface IN { v: V | null; u: V; }
@noinline function mkK(): K { return new K(); }
@noinline function mkKN(): KN { return new KN(); }
@noinline function mkI(): IK { return new K(); }
@noinline function mkO() { return { v: new V(1), u: new V(2) }; }
@noinline function mkKD(): KD { return new KD(); }
@noinline function mkIO(): IO { return new KO(); }
@noinline function mkIN(): IN { return new KN(); }
function churn() { const hold: K[] = []; for (let i = 0; i < 64; i++) { hold.push(new K()); } }
function nullishField(): number {
    let p = mkKN();
    p.v ??= (p = mkKN(), churn(), new V(5));
    churn();
    return (p.v ? p.v.x : 100) + p.u.w.x;
}
function selfClosure(): number {
    let p = mkK();
    const r = () => { p.v = (p = mkK(), churn(), new V(5)); return 0; };
    r();
    churn();
    return p.v.x + p.u.w.x;
}
function viaInterface(): number {
    let p: IK = mkI();
    p.v = (p = mkI(), churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x;
}
function viaLiteral(): number {
    let p = mkO();
    p.v = (p = mkO(), churn(), new V(5));
    churn();
    return p.v.x + p.u.w.x;
}
function middleReplaced(): number {
    let p = mkK();
    p.v.w = (p.v = new V(3), churn(), new W(5));
    churn();
    return p.v.x + p.v.w.x + p.u.w.x;
}
function middleReplacedInBase(): number {
    let q = mkKD();
    q.v.w = (q.v = new V(3), churn(), new W(6));
    churn();
    return q.v.x + q.v.w.x + q.z.w.x;
}
function optionalInterfaceField(): number {
    let p: IO = mkIO();
    p.v = (p = mkIO(), churn(), new V(5));
    churn();
    return (p.v ? p.v.x : 100) + p.u.w.x;
}
function nullishThroughInterface(): number {
    let q: IN = mkIN();
    q.v ??= (q = mkIN(), churn(), new V(6));
    churn();
    return (q.v ? q.v.x : 100) + q.u.w.x;
}
function main() {
    let s = 0;
    for (let i = 0; i < 2000; i++) {
        s += nullishField() + selfClosure() + viaInterface() + viaLiteral() + middleReplaced() + middleReplacedInBase() +
            optionalInterfaceField() + nullishThroughInterface();
    }
    print(s);
}
