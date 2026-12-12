// -mm=own --own-fallback=count: one call is given a counted field read and an array literal's local twice, the
// callee keeping the array through one parameter and reading the other: both are counted - the local declared from
// the literal keeps rc's ops but the retain where it is declared (own's literal has its owner already).
class Node {
    constructor(public v: number) {}
}

class Holder {
    node: Node | null = null;
    arr: Node[] | null = null;
}

let current = new Holder();
let keepA = new Holder();

function replace(n: Node, a: Node[], b: Node[]) {
    current = new Holder();
    keepA.arr = a;
    keepA = new Holder();
    return n.v + b.length;
}

function main() {
    let sum: number = 0;
    for (let i = 0; i < 10; i++) {
        current.node = new Node(i);
        const a = [new Node(i)];
        sum += replace(current.node!, a, a);
    }

    print(sum);
    print("done.");
}
