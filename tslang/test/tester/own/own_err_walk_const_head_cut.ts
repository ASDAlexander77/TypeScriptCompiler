// -mm=own (TSLANG 235): a cursor walking from a `const` that holds the head borrows the list; cutting the list
// through the head while the cursor still reads what was cut is refused.
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }

function main() {
    const a = new L(0); a.next = new L(1); a.next.next = new L(2);
    let s: int = 0;
    let q: L | null = a;
    while (q) { if (q.i == 1) a.next = null; s += q.i; q = q.next; }
    print(s);
}
