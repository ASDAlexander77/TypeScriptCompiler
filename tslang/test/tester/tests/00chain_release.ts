// A long chain of objects, each holding the next, is freed in a loop: 20,000 nodes overflowed the stack under
// -mm=own, one call for each node (#1844)
class ChainNode {
    constructor(public v: number, public label: string, public next: ChainNode | null) {}
}

function build(n: number) {
    let head: ChainNode | null = null;
    for (let i = 0; i < n; i++) head = new ChainNode(i, "n" + i, head);
    return head;
}

function sum(head: ChainNode | null) {
    let total: number = 0;
    let p = head;
    while (p) {
        total += p.v;
        p = p.next;
    }

    return total;
}

function main() {
    for (let round = 0; round < 3; round++) {
        const head = build(300000);
        assert(sum(head) == 44999850000, "the chain");
    }

    print("done.");
}
