// -mm=own: `r` holds what `mk` returns, an object that keeps `n`, then a new literal; each value of `r` is
// released whole (object-literal references: `mk` keeps its parameter in the object it returns).
class Node {
    v = 0;

    constructor(v: number) {
        this.v = v;
    }
}

type Rec = { s: Node; k: number };

function mk(n: Node): Rec {
    return { s: n, k: 1 };
}

function main() {
    const n = new Node(5);
    let r = mk(n);
    assert(r.s.v == 5);
    r = { s: new Node(7), k: 2 };
    assert(r.s.v == 7);
    print("done.");
}
