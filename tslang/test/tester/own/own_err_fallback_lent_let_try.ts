// -mm=own rejects (#1201): a `let` declared from a result a call lends and given such a result again inside a `try`
// whose call can throw. --own-fallback=count gives each lent result rc's count right after its call (a call in the `try`
// too) and the `let`'s releases give them back, past the `catch` as at the `return`: it prints rc's 30.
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
