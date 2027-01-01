// Refused before #2978: what a call hands back of what it was given is now counted where neither a move nor a borrow is
// proven (own warns), and the output is what gc prints. What it was written for:
// -mm=own rejects; --own-fallback=count counts (#1245): `e` is declared from a result `id` lends and given one `nn`
// lends, then the field it was read from is given a new value. The fallback holds `nn`'s result in a hidden local to
// the exit; `e` only borrows it (own erased its releases), so it takes no count of its own. One more count, taken as if
// `e` released it, was never given back: one Node leaked per call.
class Node {
    constructor(public x: number) {}
}

class H {
    f: Node = new Node(1);
    g: Node | null = new Node(2);
}

function nn(n: Node | null): Node {
    return n!;
}

function id(n: Node): Node {
    return n;
}

function once(r: number): number {
    const h = new H();
    let e = id(h.f);
    if (r % 2 == 0) {
        e = nn(h.g);
    }

    h.g = new Node(5);
    return e.x;
}

function main() {
    let sum: number = 0;
    for (let r = 0; r < 1000; r++) {
        sum += once(r);
    }

    assert(sum == 1500, "sum");
    print("done.");
}
