// -mm=own --own-fallback=count: `g.node = f(h)` where `f` returns `h.node`, kept in a field that may be null.
// Own refuses it (the result is lent: `f` took no count for it). With the flag the value is counted: a hidden
// local holds a count of it to the end of the function, and the count rc's callee takes for its return is taken
// beside the call, which is the field's. It was an error with the flag too while only a plain object or array
// was held, not one that may be missing.
class Node {
    constructor(public v: number) {}
}

class Holder {
    node: Node | null = null;
}

function f(h: Holder) {
    return h.node!;
}

function main() {
    const h = new Holder();
    const g = new Holder();
    h.node = new Node(1);
    g.node = f(h);
    assert(g.node.v == 1 && h.node!.v == 1, "both hold it");
    print(g.node.v);
    print("done.");
}
