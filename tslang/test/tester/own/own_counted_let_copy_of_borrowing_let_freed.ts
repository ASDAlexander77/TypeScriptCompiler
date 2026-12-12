// -mm=own: `inner`, a copy of `p` that only borrows `head.next`, then `p` read after `cut` may have freed it: `p` is
// counted, with a warning (USER RULING 11-27), and prints 2 as gc does. Was own_err_let_copy_of_borrowing_let_freed:
// refused, the dry run taking the copy for a move of `p` (#1292).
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
    let inner: LN | null = p;
    inner = inner.next;
    cut(head);
    return p.value;
}

function main() {
    const a = new LN(1);
    a.next = new LN(2);
    print(walk(a));
}
