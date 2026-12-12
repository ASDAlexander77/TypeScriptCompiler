// -mm=own: copies of a walking `let` read where nothing frees what it borrows compile, and stay borrows: before the
// call that may free it (`cut` after the read), and in a loop where the copy is declared again each round (#1292: a
// copy's borrow starts at its declaration)
class LN {
    next: LN | null = null;
    constructor(public value: number) {}
}

@noinline function cut(h: LN) {
    h.next = null;
}

function before(head: LN): number {
    let p: LN | null = head;
    p = p.next!;
    let inner = p;
    const v = inner.value;
    cut(head);
    return v;
}

function sum(head: LN): number {
    let s = 0;
    let p: LN | null = head;
    while (p) {
        let inner = p;
        s += inner.value;
        const nx = inner.next;
        if (nx) {
            inner = nx;
            s += inner.value;
        }
        p = p.next;
    }
    return s;
}

function main() {
    let t = 0;
    for (let i = 0; i < 1000; i++) {
        const a = new LN(1);
        a.next = new LN(2);
        a.next.next = new LN(3);
        t += sum(a) + before(a);
    }
    assert(t == 13000, "sum and before");
    print("done.");
}
