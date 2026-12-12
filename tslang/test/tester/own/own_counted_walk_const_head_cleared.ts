// -mm=own (TSLANG 235): a cursor stepped from a `const` head, used after a call empties the head's link: counted, with a
// warning (USER RULING 11-27), printing 1 as gc does. Was own_err_walk_const_head_cleared: refused (#1292).
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
function clear(n: L) { n.next = null; }

function main() {
    const a = new L(0); a.next = new L(1); a.next.next = new L(2);
    let s: int = 0;
    let q: L | null = a;
    q = q.next;
    clear(a);
    if (q) s += q.i;
    print(s);
}
