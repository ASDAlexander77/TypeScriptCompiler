// -mm=own: two locals on one node (`const p = q; q = q.next`); cutting through one while the other reads is refused.
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
function main() {
    const a = new L(0); a.next = new L(1); a.next.next = new L(2);
    let s: int = 0;
    let q: L | null = a;
    while (q) { const p = q; q = q.next; p.next = null; if (q) s += q.i; }
    print(s);
}
