// -mm=own rejects, with --own-fallback=count too (#1201): a `let` declared from a result a call lends and given such a
// result again inside a `try` whose call can throw. The count right after the call is given back by the `let`'s own
// releases, which no unwind leg makes yet, so a function with a `try` keeps its error.
class Node {
    constructor(public x: number) {}
}

class H {
    f: Node = new Node(1);
    g: Node | null = new Node(2);
    arr: Node[] = [];
}

function nn(n: Node | null): Node {
    return n!;
}

function id(n: Node): Node {
    return n;
}

function boom(r: number): Node {
    if (r % 7 == 0) throw r;
    return new Node(r);
}

function once(r: number): number {
    let s: number = 0;
    const h = new H();
    let e = id(h.f);
    try {
        e = nn(h.g);
        h.arr.push(e);
        boom(r);
    } catch {
        s += 1;
    }

    h.g = null;
    return s + e.x;
}

function main() {
    let sum: number = 0;
    for (let r = 0; r < 14; r++) {
        sum += once(r);
    }

    print(sum);
}
