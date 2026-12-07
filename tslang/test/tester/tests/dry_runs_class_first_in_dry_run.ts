// `main` has no `return <value>`, so it has no discovery-pass body (cheap dry runs phase 2 A): `mk<s32>` is first
// instantiated by the real pass, and its dry run, there, is the first to meet Holder<s32>. Generated in that dry run,
// what the class put in the globals map went with the dry run's scope, and the real body of mk<s32> generated the
// class again: "redefinition of symbol named 'Holder<si32>..rtti'" (sanitize/leaks_more.ts, the Linux CI legs).
// A class of the same name that is not generic sits beside it, as in leaks_more.ts.
class Holder<T> {
    constructor(public items: T[]) {}
}

function mk<T>(xs: T[]) {
    return new Holder(xs);
}

class Holder {
    s: string = "";
}

function main() {
    const h = new Holder();
    assert(mk([1, 2, 3]).items.length == 3);
    assert(h.s.length == 0);
    print("done.");
}
