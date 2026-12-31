// #2850: a field of an object whose type names itself, given to a function that keeps it and refilled with its result;
// #2851: an object read out of a field that is replaced while it is used
type T = { v: number; l: T | null; r: T | null; s: string };

function insert(t: T | null, v: number): T {
    if (!t) return { v, l: null, r: null, s: "n" + v };
    if (v < t.v) t.l = insert(t.l, v); else t.r = insert(t.r, v);
    return t;
}
function text(t: T | null): string { return t ? text(t.l) + t.s + " " + text(t.r) : ""; }
function size(t: T | null): number { return t ? size(t.l) + 1 + size(t.r) : 0; }

interface N { v: number; next: N | null }
interface L { head: N | null }
function add(p: N | null, v: number): N { if (!p) return { v, next: null }; p.next = add(p.next, v); return p; }
function pop(l: L) { if (l.head) l.head = l.head.next; }
function list(p: N | null): string { let s = ""; while (p) { s += p.v; p = p.next; } return s; }

type P = { x: number; name: string };
class Holder {
    cur: P = { x: 1, name: "a" + 1 };
    next(x: number) { this.cur = { x, name: "a" + x }; }
    before(x: number): string { const c = this.cur; this.next(x); return c.name + c.x + this.cur.name; }
}

function main() {
    let t: T | null = null;
    for (const v of [5, 2, 8, 1, 9, 3, 7]) t = insert(t, v);
    assert(text(t) == "n1 n2 n3 n5 n7 n8 n9 ");
    let n = 0;
    for (let k = 0; k < 300; k++) {
        let u: T | null = null;
        for (let i = 0; i < 10; i++) u = insert(u, (i * 7 + k) % 23);
        n += size(u);
    }
    assert(n == 3000);

    const l: L = { head: null };
    for (let i = 1; i < 5; i++) l.head = add(l.head, i);
    assert(list(l.head) == "1234");
    pop(l);
    pop(l);
    assert(list(l.head) == "34");
    pop(l);
    pop(l);
    pop(l);
    assert(!l.head);

    const h = new Holder();
    assert(h.before(7) == "a11a7");
    assert(h.before(8) == "a77a8");
    print("done.");
}
