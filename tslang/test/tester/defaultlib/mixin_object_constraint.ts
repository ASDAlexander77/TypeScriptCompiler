// A mixin constrained by `new (...a: any[]) => object` given a class or a class expression (#2045): `object` is anything
// but a primitive, a class object too. It was "can't instantiate function ... not all generic types can be identified".
const Base = class { hello() { return "hi"; } };
class Named { constructor(public name: string = "n") {} }
function withTag<T extends new (...a: any[]) => object>(C: T) { return class extends C { tag = "tagged"; }; }
function make<T extends new () => object>(C: T) { return new C(); }
type IsObject<X> = X extends object ? "yes" : "no";

function main() {
    const B = withTag(Base);
    const b = new B();
    assert(b.hello() == "hi" && b.tag == "tagged", "class expression");
    const N = withTag(Named);
    const n = new N();
    assert(n.name == "n" && n.tag == "tagged", "class");
    assert((make(Named) as Named).name == "n", "new () => object");
    const yes: IsObject<Named> = "yes";
    const arr: IsObject<number[]> = "yes";
    const no: IsObject<number> = "no";
    assert(yes == "yes" && arr == "yes" && no == "no", "extends object");
    print("done.");
}
