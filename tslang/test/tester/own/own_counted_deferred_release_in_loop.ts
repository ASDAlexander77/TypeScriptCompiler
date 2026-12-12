// The release `a.next = null` runs on every turn of the loop while `q` still reads the old value: `q` is counted, with a
// warning (USER RULINGS 11-27, 12-10), and prints 6 as gc does. Was own_err_deferred_release_in_loop: refused, one
// temporary not holding every old value to the exit (TSLANG 247), and `q` never counted (#1292).
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
function main() { let s: int = 0; for (let j: int = 0; j < 3; j++) { const a = new L(0); a.next = new L(1 + j); let q: L | null = a; q = q.next; a.next = null; if (q) s += q.i; } print(s); }
