// A field's value moved into the literal that refills the field: `this.head = { v, next: this.head }`, of a class, an
// object type, an interface, an element of an array (-mm=own refused each, #2855); and a field given to a function with a
// text read out of the same object (-mm=own used it after it was freed, #2857)
type N = { v: number; next: N | null };
type T = { s: string; next: T | null };
interface Head { head: N | null }

function digits(p: N | null): number { let s = 0; while (p) { s = s * 10 + p.v; p = p.next; } return s; }

function push(l: Head, v: number) { l.head = { v, next: l.head }; }

class Texts {
    head: T | null = null;
    n = 0;
    push(s: string) { this.head = { s: s + "!", next: this.head }; this.n++; }
    maybe(b: boolean) { if (b) { this.head = { s: "m" + (this.head ? this.head.s : "-"), next: this.head }; } }
    wrap() { const t: T = { s: "w" + this.n, next: this.head }; this.head = t; return t.s; }
    text() { let r = ""; let p = this.head; while (p) { r += p.s + ","; p = p.next; } return r; }
}

type Tree = { v: number; l: Tree | null; r: Tree | null; tags: string[] };
class Trees {
    root: Tree | null = null;
    top(v: number) { this.root = { v, l: this.root, r: { v: v + 1, l: null, r: null, tags: [] }, tags: ["t" + v, "u"] }; }
}
function sum(t: Tree | null): number { return t ? t.v * 3 + t.tags.length + sum(t.l) + sum(t.r) * 2 : 1; }

class Table {
    slots: { h: N | null }[] = [{ h: null }, { h: null }];
    one = { h: null as N | null };
    add(b: number, v: number) { this.slots[b].h = { v, next: this.slots[b].h }; }
    addByName(b: number, v: number) { const s = this.slots[b]; s.h = { v, next: s.h }; }
    addOne(v: number) { this.one.h = { v, next: this.one.h }; }
}

class Node1 { constructor(public s: string, public next: Node1 | null) {} }
class Kept {
    b: Node1 | null = new Node1("a" + 1, null);
    again() { this.b = remade(this.b, this.b!.s); }
    joined(v: string) { this.b = remade(this.b, v + "x"); }
}
function remade(p: Node1 | null, s: string): Node1 { if (p) { p.next = null; } p = null; return new Node1(s + "1", null); }

function main() {
    for (let k = 0; k < 50; k++) {
        const l: Head = { head: null };
        for (let i = 1; i < 5; i++) push(l, i);
        assert(digits(l.head) == 4321, "object type");

        const ls: Head[] = [{ head: null }, { head: null }];
        for (let i = 0; i < 6; i++) { const e = ls[i % 2]; e.head = { v: i, next: e.head }; }
        assert(digits(ls[0].head) == 420 && digits(ls[1].head) == 531, "elements");

        const t = new Texts();
        t.maybe(true); t.push("a" + k); t.maybe(k % 2 == 0);
        assert(t.wrap() == "w1", "the literal's local");
        assert(t.text() == (k % 2 == 0 ? `w1,ma${k}!,a${k}!,m-,` : `w1,a${k}!,m-,`), "texts");

        const r = new Trees();
        r.top(1); r.top(3);
        assert(sum(r.root) == 65, "trees");

        const h = new Table();
        h.add(0, 1); h.add(1, 2); h.add(0, 3); h.addByName(1, 4); h.addOne(5); h.addOne(6);
        assert(digits(h.slots[0].h) == 31 && digits(h.slots[1].h) == 42 && digits(h.one.h) == 65, "table");
    }

    const m = new Kept();
    for (let i = 0; i < 100; i++) m.again();
    assert(m.b!.s.length == 102, "its own text");
    m.joined("v");
    assert(m.b!.s == "vx1", "a text made for the call");
    print("done.");
}
