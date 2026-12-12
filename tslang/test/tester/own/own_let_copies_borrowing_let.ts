// -mm=own: a `let` declared from another that only borrows (`let p = head; ... p = p.next`, TSLANG 56), or from a
// parameter's named `const`, and given reads of places after (`let inner = p; inner = inner.next`), borrows what that
// one borrows: its declaration is no move of the value, which is still read after (`p.next`, `p.value`).
class LN {
    next: LN | null = null;
    constructor(public value: number) {}
}

function list() {
    const head = new LN(1);
    head.next = new LN(2);
    head.next.next = new LN(3);
    head.next.next.next = new LN(4);
    return head;
}

// a loop in a loop, the inner one walking from where the outer one is
function pairs(head: LN | null): number {
    let count = 0;
    let p = head;
    while (p !== null) {
        let inner = p;
        for (let i = 0; i < 2 && inner !== null; i++) {
            inner = inner.next;
            count += 1;
        }
        p = p.next;
    }
    return count;
}

// one step of the copy in each round of the outer loop
function steps(head: LN | null): number {
    let sum = 0;
    let p = head;
    while (p !== null) {
        let inner: LN | null = p;
        inner = inner.next;
        sum += p.value + (inner !== null ? inner.value : 0);
        p = p.next;
    }
    return sum;
}

// a parameter's named const
function second(head: LN): number {
    const p = head;
    let inner = p;
    inner = inner.next!;
    return p.value * 10 + inner.value;
}

function main() {
    const head = list();
    assert(pairs(head) == 7, "pairs");
    assert(steps(head) == 1 + 2 + 2 + 3 + 3 + 4 + 4, "steps");
    assert(second(head) == 12, "second");
    assert(head.value == 1 && head.next!.value == 2, "the list is whole");
    print("done.");
}
