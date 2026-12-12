// -mm=own --own-fallback=count still rejects: `nx` is read after it is stored into `n` (`n = nx; ... nx.v`). Its count
// moved to right after the read is the one `n` takes at that store: after it, nothing of `nx`'s own holds the node,
// and `n` may be given another value while `nx` is still read. Under rc `nx` has a slot of its own; own folds it.
class Node {
    next: Node | null = null;
    constructor(public v: number) {}
}

class List { head: Node | null = null; }

function f(l: List) {
    let s = 0;
    let n = l.head;
    while (n) {
        const nx = n.next;
        n.next = null;
        n = nx;
        if (nx) s += nx.v;
    }
    return s;
}

function main() { const l = new List(); l.head = new Node(1); l.head.next = new Node(2); print(f(l)); }
