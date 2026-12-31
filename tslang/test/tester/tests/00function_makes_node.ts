// A function that returns a literal of its parameter, whose result replaces what it was given (#2858, refused by -mm=own)
type Node1 = { v: number; next: Node1 | null };
type Named = { k: string; v: number; next: Named | null };
type Tree = { v: number; l: Tree | null; r: Tree | null };

function cons(v: number, next: Node1 | null): Node1 { return { v, next }; }
function consTwo(v: number, next: Node1 | null): Node1 { return cons(v, cons(v + 1, next)); }
function consOrDrop(v: number, next: Node1 | null): Node1 {
    if (v == 2) return { v: 9, next: null };
    return { v, next };
}
const consArrow = (v: number, next: Node1 | null): Node1 => ({ v, next });
function named(k: string, v: number, next: Named | null): Named { return { k, v, next }; }
function node(v: number, l: Tree | null, r: Tree | null): Tree { return { v, l, r }; }

function text(e: Node1 | null): string {
    let r = "";
    while (e) { r += e.v + " "; e = e.next; }
    return r;
}

function namedText(e: Named | null): string {
    let r = "";
    while (e) { r += e.k + e.v + " "; e = e.next; }
    return r;
}

function reversed(e: Node1 | null): Node1 | null {
    let r: Node1 | null = null;
    while (e) { r = cons(e.v, r); e = e.next; }
    return r;
}

function treeText(t: Tree | null): string { return t ? "(" + treeText(t.l) + t.v + treeText(t.r) + ")" : ""; }

// the object the field is in is given too, where the function reaches nothing by it
class Stack {
    private top: Node1 | null = null;
    size = 0;
    private make(v: number, next: Node1 | null): Node1 { this.size++; return { v, next }; }
    push(v: number) { this.top = this.make(v, this.top); }
    text() { return text(this.top); }
}

class SearchTree {
    root: Tree | null = null;
    size = 0;
    private insert(t: Tree | null, v: number): Tree {
        if (!t) { this.size++; return node(v, null, null); }
        if (v < t.v) t.l = this.insert(t.l, v);
        else if (v > t.v) t.r = this.insert(t.r, v);
        return t;
    }
    add(v: number) { this.root = this.insert(this.root, v); }
}

function main() {
    for (let k = 0; k < 20; k++) {
        const l: { head: Node1 | null } = { head: null };
        const b: (Node1 | null)[] = [null, null];
        let h: Node1 | null = null, two: Node1 | null = null, some: Node1 | null = null, a: Node1 | null = null;
        let n: Named | null = null;
        for (let i = 0; i < 5; i++) {
            l.head = cons(i, l.head);
            b[i % 2] = cons(i, b[i % 2]);
            h = cons(i, h);
            two = consTwo(i * 2, two);
            some = consOrDrop(i, some);
            a = consArrow(i, a);
            n = named("n" + i, i, n);
        }

        assert(text(l.head) == "4 3 2 1 0 ");
        assert(text(b[0]) == "4 2 0 " && text(b[1]) == "3 1 ");
        assert(text(h) == "4 3 2 1 0 " && text(reversed(h)) == "0 1 2 3 4 ");
        assert(text(two) == "8 9 6 7 4 5 2 3 0 1 ");
        assert(text(some) == "4 3 9 ");
        assert(text(a) == "4 3 2 1 0 ");
        assert(namedText(n) == "n44 n33 n22 n11 n00 ");

        const s = new Stack();
        for (let i = 0; i < 4; i++) s.push(i);
        assert(s.text() == "3 2 1 0 " && s.size == 4);

        const t = new SearchTree();
        for (let i = 0; i < 9; i++) t.add((i * 5) % 7);
        assert(treeText(t.root) == "(0(((1(2))3(4))5(6)))" && t.size == 7);
        t.root = node(100, t.root, null);
        assert(treeText(t.root) == "((0(((1(2))3(4))5(6)))100)");
    }

    print("done.");
}
