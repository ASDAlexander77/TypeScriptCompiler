// -mm=own: accepted since deferred releases (TSLANG 247): the assignment's release of the field's old value,
// which a local still uses, is kept in a temporary and freed at the function's exit. Was own_err_walk_lent_copy_cleared:
// a `let` given a lending call of a walking local (`let z = nn(c)`), the list's head cleared under it.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
function nn(n: L | null): L { return n!; }
class H {
    head: L | null = null;
    walk(): int { let c = this.head; c = c!.next; const e = nn(c); let z: L | null = e; this.head = null; churn(); z = z!.next; return z ? z.i : -1; }
}
function main() {
    let t: int = 0;
    for (let i: int = 0; i < 1000; i++) { const h = new H(); h.head = new L(1); h.head!.next = new L(2); h.head!.next!.next = new L(3); t += h.walk(); }
    const h = new H(); h.head = new L(1); h.head!.next = new L(2); h.head!.next!.next = new L(3);
    print(h.walk(), h.head === null, t);
}
