// -mm=own rejects: `inner`, a copy of `p` that only borrows `head.next`, is read after `cut` may have freed it.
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
