// -mm=own (TSLANG 235): a cursor walking from a `const` that holds the head borrows the list; cutting the list through
// the head on a turn of the loop while the cursor still reads what was cut: the cursor is counted, with a warning
// (USER RULINGS 11-27, 12-10), and prints 3 as gc does. Was own_err_walk_const_head_cut: refused, a release in a loop
// not deferred (TSLANG 247), and the cursor never counted (#1292: the dry run decides no walks).
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }

function main() {
    const a = new L(0); a.next = new L(1); a.next.next = new L(2);
    let s: int = 0;
    let q: L | null = a;
    while (q) { if (q.i == 1) a.next = null; s += q.i; q = q.next; }
    print(s);
}
