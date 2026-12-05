// -mm=own: a copy of a walking local (`const e = p`) borrows what the walk does; cutting the list it reads is refused.
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
function main() {
    const a = new L(0); a.next = new L(1); a.next.next = new L(2);
    let s: int = 0;
    let p: L | null = a;
    while (p) { const e = p; p = e.next; if (e.i == 1) a.next = null; s += e.i; }
    print(s);
}
