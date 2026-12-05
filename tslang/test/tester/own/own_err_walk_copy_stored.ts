// -mm=own: a copy of a walking local (`const e = p`) borrows the list; storing it into a field is refused.
class L { i: int; next: L | null = null; constructor(i: int) { this.i = i; } }
class H { t: L | null = null; }
function main() {
    const a = new L(0); a.next = new L(1);
    const h = new H();
    let p: L | null = a;
    while (p) { const e = p; p = e.next; h.t = e; }
    print(h.t!.i);
}
