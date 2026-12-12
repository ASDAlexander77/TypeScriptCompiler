// -mm=own: `inner`, a `const` copy of the walking `p`, read after `cut` may have freed what `p` borrows (`head.next`):
// `p` is counted, with a warning, and prints 2 as gc does. It was compiled with no count, reading the freed node, then
// refused (#1292).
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
    const inner = p;
    cut(head);
    return inner.value;
}

function main() {
    const a = new LN(1);
    a.next = new LN(2);
    print(walk(a));
}
