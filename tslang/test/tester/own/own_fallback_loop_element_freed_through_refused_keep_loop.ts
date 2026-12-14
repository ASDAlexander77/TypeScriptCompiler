// -mm=own --own-fallback=count (#1383): a callee that keeps a parameter plain own refuses it to keep (an override its
// class family's other members do not agree with - pushing it, splicing it in, wrapping it in a Shared, throwing it - an
// object literal holding it, the elements of an array parameter).
// The flag counts that keep in the callee, but the call carries no kept facts; the signature pass now says the callee
// may keep the argument (OWN_CAPTURED_ARGS_ATTR_NAME), so the caller's for-of element over the local is counted while a
// call reaches the object where the callee kept it and empties its array. Same output as rc.
class W { x: number; constructor(x: number) { this.x = x; } }
class N { w: W; constructor(x: number) { this.w = new W(x); } }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(777)); } }
class K {
    arr: N[] = [new N(2), new N(3)];
    drain(): number { this.arr.length = 0; this.arr.push(new N(5)); this.arr.push(new N(6)); churn(); return 1; }
}
class Base { ks: K[] = []; add(k: K): void { } drainAll(): number { let n = 0; for (const k of this.ks) n += k.drain(); return n; } }
class Der extends Base { add(k: K): void { this.ks.push(k); } }
class Splicer extends Base { add(k: K): void { this.ks.splice(0, 0, k); } }
class SBase { hs: Shared<K>[] = []; add(k: K): void { } drainAll(): number { let n = 0; for (const h of this.hs) n += h.value.drain(); return n; } }
class SDer extends SBase { add(k: K): void { this.hs.push(new Shared(k)); } }
const G: K[] = [];
function drainG(): number { let n = 0; for (const k of G) n += k.drain(); return n; }
class TBase { add(k: K): void { } }
class TDer extends TBase { add(k: K): void { throw k; } }
const keepO: { k: K }[] = [];
function keepLiteral(k: K): void { keepO.push({ k: k }); }
function drainLiterals(): number { let r = 0; for (const o of keepO) r += o.k.drain(); return r; }
const keepK: K[] = [];
function keepAll(ks: K[]): void { for (const k of ks) keepK.push(k); }
function drainKept(): number { let r = 0; for (const k of keepK) r += k.drain(); return r; }
function main() {
    let s: number = 0;
    for (let i = 0; i < 2000; i++) {
        const k1 = new K();
        const reg: Base = new Der();
        reg.add(k1);
        for (const x of k1.arr) { reg.drainAll(); s += x.w.x; }
        const k2 = new K();
        keepLiteral(k2);
        for (const x of k2.arr) { drainLiterals(); s += x.w.x; }
        keepO.length = 0;
        const k3 = new K();
        keepAll([k3]);
        for (const x of k3.arr) { drainKept(); s += x.w.x; }
        keepK.length = 0;
        const k4 = new K();
        const sp: Base = new Splicer();
        sp.add(k4);
        for (const x of k4.arr) { sp.drainAll(); s += x.w.x; }
        const k5 = new K();
        const sh: SBase = new SDer();
        sh.add(k5);
        for (const x of k5.arr) { sh.drainAll(); s += x.w.x; }
        const k6 = new K();
        const th: TBase = new TDer();
        try { th.add(k6); } catch (e) { G.push(e as K); }
        for (const x of k6.arr) { drainG(); s += x.w.x; }
        G.length = 0;
    }
    print(s);
}
