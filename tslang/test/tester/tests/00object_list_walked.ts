// Lists of an object type changed while they are walked: a node taken out, one put in, the rest cut off (-mm=own refused each
// for an object type and took it for a class, #2858)
type N = { v: number; s: string; next: N | null };
type L = { head: N | null };
function make(n: number): L { const l: L = { head: null }; for (let i = n; i > 0; i--) l.head = { v: i, s: "s" + i, next: l.head }; return l; }
function remove(l: L, v: number) { if (!l.head) return; if (l.head.v === v) { l.head = l.head.next; return; } let p = l.head; while (p.next) { if (p.next.v === v) { p.next = p.next.next; return; } p = p.next; } }
function append(l: L, v: number) { if (!l.head) { l.head = { v, s: "a" + v, next: null }; return; } let p = l.head; while (p.next) p = p.next; p.next = { v, s: "a" + v, next: null }; }
function insertAfter(l: L, at: number, v: number) { let p = l.head; while (p) { if (p.v === at) { p.next = { v, s: "i" + v, next: p.next }; return; } p = p.next; } }
function cutAfter(l: L, at: number) { let p = l.head; while (p && p.v !== at) p = p.next; if (p) p.next = null; }
function odd(l: L) { let p = l.head; while (p && p.next) { p.next = p.next.next; p = p.next; } }
function text(l: L): string { let r = ""; let p = l.head; while (p) { r += p.s; p = p.next; } return r; }
function main() {
    for (let k = 0; k < 50; k++) {
        const l = make(6);
        remove(l, 3); remove(l, 1); remove(l, 9); append(l, 7); insertAfter(l, 4, 8);
        assert(text(l) == "s2s4i8s5s6a7", text(l));
        cutAfter(l, 6);
        assert(text(l) == "s2s4i8s5s6", text(l));
        odd(l);
        assert(text(l) == "s2i8s6", text(l));
        remove(l, 2);
        assert(text(l) == "i8s6", text(l));
    }

    print("done.");
}
