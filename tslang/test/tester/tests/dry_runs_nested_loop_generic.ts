// A loop in a loop, both writing a variable a test narrowed (`p = p.next`), in a generic function given two type
// arguments: the names each loop writes are found once per loop node and kept (cheap dry runs 1b), and both
// instances still widen `p` at each loop's head as before.

class ListNode<T> {
    next: ListNode<T> | null = null;
    constructor(public value: T) { }
}

function walk<T>(head: ListNode<T> | null): number {
    let count = 0;
    let p = head;
    while (p !== null) {
        let inner = p;
        for (let i = 0; i < 2 && inner !== null; i++) {
            inner = inner.next;
            count++;
        }
        p = p.next;
    }
    return count;
}

function main() {
    const a = new ListNode<number>(1);
    a.next = new ListNode<number>(2);
    a.next.next = new ListNode<number>(3);
    const s = new ListNode<string>("x");
    s.next = new ListNode<string>("y");
    const n = walk(a);
    const m = walk(s);
    assert(n == 5, "numbers");
    assert(m == 3, "strings");
    print(n, m);
    print("done.");
}
