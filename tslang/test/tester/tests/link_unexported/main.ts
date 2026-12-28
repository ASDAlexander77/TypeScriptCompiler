import { B, make, Abs, Fin, NumGen, Gen, mk } from './base';
class C extends B { public c = 2; mine(): number { return this.hid() + this.prot() + this.c; } }
class D extends Abs { a(): number { return 1; } }
class E1 extends NumGen { more(): number { return this.useQ(); } }
class F1 extends Gen<string> { up(): string { return this.get() + "!"; } }
function main() {
    const c = new C();
    print(c.mine(), c.usePriv(), C.st(), c.acc, c.usePacc(), c.useOwn(), B.useps(), c.useHash());
    print(make().show(), new D().both(), new Fin().g(), new E1(3).more(), new F1("s").up(), mk().area());
    const b: B = c; print(b.hid(), b.useOwn());
}
