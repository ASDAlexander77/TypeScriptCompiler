// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_list_lookahead_cut:
// `k` names the node `c.next = null` cuts off a walking local's node.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class Node {
    next: Node | null = null;
    constructor(public v: number) {}
}
class List {
    head: Node | null = null;
    f() {
        let c = this.head;
        if (!c) return -1;
        c = c.next;
        if (!c) return -1;
        const k = c.next;
        c.next = null;
        churn();
        return k ? k.v : -2;
    }
}
function build(): List {
    const l = new List();
    l.head = new Node(1);
    l.head.next = new Node(2);
    l.head.next.next = new Node(3);
    l.head.next.next.next = new Node(4);
    return l;
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += build().f();
    const l = build();
    const a = l.f();
    const b = l.f();
    print(a, b, l.head!.next!.v, t);
}
