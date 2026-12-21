// The text of a class instance with no toString of its own or of a base: "[object Object]", as gc and rc give it.
// Under -mm=own print(v) was "Class member 'toString' can't be found" (#2036), and so was sort(f) of class instances
// (#2056), whose default string comparison is made even where a comparison is given.
class V {
    constructor(public n: number) {}
}

class Emp {
    constructor(public name: string, public sal: number) {}
}

function main() {
    const v = new V(1);
    print(v);
    assert(`${v}` == "[object Object]" && String(v) == "[object Object]" && "" + v == "[object Object]", "text");

    const es = [new Emp("z", 10), new Emp("y", 30), new Emp("x", 20)];
    es.sort((p, q) => p.sal - q.sal);
    assert(es.map((e) => e.name).join(",") == "z,x,y", "sort with a comparison");

    // (every text alike: the sort keeps the order)
    es.sort();
    assert(es.map((e) => e.name).join(",") == "z,x,y", "sort with none");
    print("done.");
}
