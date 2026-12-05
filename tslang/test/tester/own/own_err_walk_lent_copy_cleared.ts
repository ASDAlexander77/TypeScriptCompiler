// -mm=own: a `let` given a lending call of a walking local (`let z = nn(c)`) borrows the field; clearing it in a call (`this.clear()`) is refused:
// a release in another function is not deferred.
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
function nn(n: L | null): L { return n!; }
class H {
    head: L | null = null;
    clear() { this.head = null; }
    walk() { let c = this.head; c = c!.next; const e = nn(c); let z: L | null = e; this.clear(); z = z!.next; print(z === null); }
}
function main() { const h = new H(); h.head = new L(1); h.head!.next = new L(2); h.walk(); }
