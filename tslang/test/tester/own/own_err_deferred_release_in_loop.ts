// The release `a.next = null` makes runs on every turn of the loop: one temporary cannot hold every old value until
// the function's exit, so it is not deferred and stays refused.
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
function main() { let s: int = 0; for (let j: int = 0; j < 3; j++) { const a = new L(0); a.next = new L(1 + j); let q: L | null = a; q = q.next; a.next = null; if (q) s += q.i; } print(s); }
