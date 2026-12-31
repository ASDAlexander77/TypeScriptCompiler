// -mm=own: `this.head = h.next` lets go of the node `h` names, which is read after it: the node is counted here (#2872).
// It was refused.
class Node {
    next: Node | null = null;
    constructor(public v: number) {}
}

class List {
    head: Node | null = null;
    f(): number {
        const h = this.head;
        if (!h) return -1;
        this.head = h.next;
        return h.v;
    }
}

function main() { const l = new List(); l.head = new Node(1); assert(l.f() == 1 && l.f() == -1); print("done."); }
