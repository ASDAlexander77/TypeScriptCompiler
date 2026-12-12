// -mm=own: `inner`, a copy of the walking `p` (never given another value), read after `cut` may have freed what `p`
// borrows (`head.next`): `p` is counted, with a warning, as a read of `p` itself there is (TSLANG 221), and prints 2 as gc
// does. It was compiled with no count, reading the freed node, then refused (#1292): the copy's uses started where `p`
// was given the read, and the dry run, which decides no borrowing copies, took the copy for a move of `p`.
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
