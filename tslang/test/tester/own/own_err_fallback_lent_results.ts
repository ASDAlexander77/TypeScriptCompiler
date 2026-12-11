// -mm=own rejects; --own-fallback=count counts (#1201): a `let` declared from a result a call lends and given such
// results again, then returned, pushed or stored - a result lent from a field (`id(h.f)`, `nn(h.g)`), a part of an
// argument (`first(h)`), a nullable `let`. Each lent result gets the share rc's callee gives it, right after the call.
// The lender is then given a new value: the counted object lives on in what it was stored into.
class Node {
    pad: number[] = [];
    constructor(public x: number) {
        for (let k = 0; k < 200; k++) this.pad.push(k);
    }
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

function first(h: H): Node {
    return h.f;
}

function churn() {
    const junk: Node[] = [];
    for (let i = 0; i < 4; i++) junk.push(new Node(9));
}

function mk(h: H, c: boolean): Node {
    let e = id(h.f);
    if (c) {
        e = nn(h.g);
    }

    return e;
}

function returned(r: number): number {
    const h = new H();
    const k = mk(h, r % 2 == 0);
    h.arr.push(k);
    h.f = new Node(3);
    h.g = null;
    churn();
    return k.x + h.arr.length;
}

function partOfArgument(): number {
    const h = new H();
    const h2 = new H();
    let e = first(h);
    e = first(h2);
    h.arr.push(e);
    h2.f = new Node(7);
    churn();
    return h.arr[0].x;
}

function nullableLet(r: number): number {
    const h = new H();
    let e: Node | null = nn(h.g);
    if (r % 2 == 0) {
        e = id(h.f);
    }

    h.arr.push(nn(e));
    h.g = null;
    churn();
    return h.arr[0].x;
}

function main() {
    let sum: number = 0;
    for (let r = 0; r < 300; r++) {
        sum += returned(r) + partOfArgument() + nullableLet(r);
    }

    assert(sum == 1500, "sum");
    print("done.");
}
