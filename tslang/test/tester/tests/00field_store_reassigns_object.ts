// TSLANG 227: `c.next = (c = c.next, null)`, in every memory model. The left side names a field of the node `c` holds,
// and the right side gives `c` the next node: under -mm=rc (and -mm=own, which counts this `c`) that released the
// node `c` held - its last reference once the step before had cut it off - and the store then released what the
// field held, and wrote null, into the freed node (a Debug CRT's heap faulted there). The node is held until the store.
class Node {
    next: Node | null = null;
    constructor(public v: number) {}
}

class List { head: Node | null = null; }

function cut(l: List) {
    let s = 0.0;
    let c = l.head;
    while (c) {
        c.next = (c = c.next, null);
        if (c) s += c.v;
    }

    return s;
}

class Junk {
    next: Junk | null = null;
    constructor(public v: number) {}
}

function churn(): number {
    // allocations of the freed node's size: a stale store into it writes into one of these
    const junk: Junk[] = [];
    for (let i = 0; i < 16; i++) {
        const j = new Junk(i);
        j.next = new Junk(i + 100);
        junk.push(j);
    }

    let s: number = 0;
    for (const j of junk) {
        if (j.next) s += j.next.v - 100;
    }

    return s;
}

function main() {
    let total: number = 0;
    for (let k = 0; k < 200; k++) {
        const l = new List();
        l.head = new Node(1);
        l.head.next = new Node(2);
        l.head.next.next = new Node(3);
        total += cut(l);
        assert(churn() == 120, "the junk is intact");
    }

    print(total);
    assert(total == 1000, "the total");
    print("done.");
}
