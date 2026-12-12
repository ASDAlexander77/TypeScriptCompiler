// -mm=own rejects: `inner`, a copy of the walking `p` (never given another value), is read after `cut` may have freed
// what `p` borrows (`head.next`). It was compiled, and read the freed node (#1292): the copy's uses started where `p` was
// given the read, and the copy's own declaration, which ends its borrow in a loop, lay between there and `cut`.
class LN {
    next: LN | null = null;
    constructor(public value: number) {}
}

@noinline function cut(h: LN) {
    h.next = null;
}

function walk(head: LN): number {
    let p: LN | null = head;
    p = p.next!;
    let inner = p;
    cut(head);
    return inner.value;
}

function main() {
    const a = new LN(1);
    a.next = new LN(2);
    print(walk(a));
}
