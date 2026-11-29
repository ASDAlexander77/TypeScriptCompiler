// TSLANG 233: an imported class's constructors. Through the module's source, overload signatures were declared as
// constructors of their own ("redefinition of symbol named 'One.constructor'"); through its declarations (-shared), a
// declared class's constructors after the first were dropped, so `new Two("q")` was refused. Each declared one is the
// exporting class's constructor of that place: `constructor`, `constructor#1`, ...
import { Two, One } from "./export_ctor_overloads";

function main() {
    const a = new Two(5);
    const b = new Two("q");
    assert(a.v == "n5" && b.v == "sq");
    const c = new One(1);
    const d = new One("z");
    assert(c.v == "u1" && d.v == "uz" && c.m(2) == "m2" && d.m("y") == "my");
    // -mm=own: the second `new` of an imported class (its `..new`) frees nothing of the first temporary
    assert(new Two(1).v + new Two("b").v == "n1sb");
    print("done.");
}
