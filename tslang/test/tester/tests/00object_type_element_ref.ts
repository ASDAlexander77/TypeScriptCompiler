// A reference to an array element of an object type (`Ref(es[i])`, as the default library's Map read its entries):
// a field read or written through it is the object's (object-literal references, #1205: it failed the verifier,
// "'ts.PropertyRef' op operand #0 must be ... tuple reference type")
type E = { h: number, k: number };
function main() {
    const es: E[] = [{ h: 1, k: 2 }, { h: 3, k: 4 }];
    const e = Ref(es[1]);
    assert(e.k == 4, "read");
    let both = false;
    if (e.h == 3 && e.k == 4) both = true;
    assert(both, "both");
    e.k = 7;
    assert(es[1].k == 7, "written");
    print("done.");
}
