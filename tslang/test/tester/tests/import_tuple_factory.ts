// A write to a tuple another module's function returned (#2410): "this write would be lost: ... a copy of a tuple that is
// used elsewhere", though the caller is all that holds it. The module's function has no body here.
import { make, makeDouble, Factory } from "./export_tuple_factory";

function byFunction() {
    let d = make(4);
    d.flag = true;
    d.size += 1;
    return d;
}

function byMethod() {
    const f = new Factory(6);
    let d = f.make();
    d[1] = true;
    return d;
}

function byValue() {
    let d = makeDouble(4);
    d.flag = true;
    return d;
}

function main() {
    const a = byFunction();
    assert(a.size == 5 && a.flag);
    const b = byMethod();
    assert(b.size == 6 && b.flag);
    const c = byValue();
    assert(c.size == 8 && c.flag);
    print("done.");
}
