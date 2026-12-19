// An array of class objects given as an array of an interface they implement (`ps: P[]` as `Named[]`): each element is
// the interface over the same object, as for object literals (#1983: "cast from array type ... is not supported", with
// no location). Not -mm=own, where the new array's elements borrow the old one's.
interface Named {
    name(): string;
}

class P implements Named {
    constructor(private n: string) {}
    name() {
        return this.n;
    }
}

class Q extends P {
    name() {
        return "q:" + super.name();
    }
}

// (joined here: the test runs without the default library, which has `join`)
function names(xs: Named[]) {
    let r = "";
    for (const x of xs) r += (r == "" ? "" : ",") + x.name();
    return r;
}

function main() {
    const ps = [new P("a"), new P("b")];
    const ns: Named[] = ps;
    assert(ns.length == 2 && ns[1].name() == "b", "a variable");
    assert(names(ps) == "a,b", "an argument");
    const qs: Q[] = [new Q("c")];
    assert(names(qs) == "q:c", "a subclass's override");
    print("done.");
}
