// A recursive function that changes the tree it walks (#2863, refused by -mm=own): it goes down from what it is given,
// and never comes to the place that holds it
class B {
    l: B | null = null;
    r: B | null = null;
    constructor(public v: number) {}
}

type T = { v: number; l: T | null; r: T | null };

class K {
    c: K[] = [];
    constructor(public v: number) {}
}

function mk(d: number, v: number): B | null {
    if (d == 0) return null;
    const b = new B(v);
    b.l = mk(d - 1, v * 2);
    b.r = mk(d - 1, v * 2 + 1);
    return b;
}

function mkT(d: number, v: number): T | null {
    return d == 0 ? null : { v, l: mkT(d - 1, v * 2), r: mkT(d - 1, v * 2 + 1) };
}

function mkK(d: number): K {
    const k = new K(d);
    if (d > 0) { k.c.push(mkK(d - 1)); k.c.push(mkK(d - 1)); }
    return k;
}

function text(b: B | null): string { return b ? "(" + text(b.l) + b.v + text(b.r) + ")" : ""; }
function textT(b: T | null): string { return b ? "(" + textT(b.l) + b.v + textT(b.r) + ")" : ""; }

function invertFirst(b: B | null) {
    if (!b) return;
    [b.l, b.r] = [b.r, b.l];
    invertFirst(b.l);
    invertFirst(b.r);
}

function invertLast(b: B | null) {
    if (!b) return;
    invertLast(b.l);
    invertLast(b.r);
    const x = b.l; b.l = b.r; b.r = x;
}

function cutBelow(b: B | null) {
    if (!b) return;
    if (b.v > 1) { b.l = null; b.r = null; }
    cutBelow(b.l);
    cutBelow(b.r);
}

function invertT(b: T | null) {
    if (!b) return;
    [b.l, b.r] = [b.r, b.l];
    invertT(b.l);
    invertT(b.r);
}

function invertT2(b: T | null) {
    if (!b) return;
    const x = b.l; b.l = b.r; b.r = x;
    invertT2(b.l);
    invertT2(b.r);
}

function prune(k: K, d: number) {
    if (d == 0) { k.c = []; return; }
    for (const e of k.c) prune(e, d - 1);
}

function count(k: K): number {
    let n = 1;
    for (const e of k.c) n += count(e);
    return n;
}

class Tree {
    root: B | null = null;
    seen = 0;
    invert(b: B | null) {
        if (!b) return;
        this.seen++;
        [b.l, b.r] = [b.r, b.l];
        this.invert(b.l);
        this.invert(b.r);
    }
}

function main() {
    for (let i = 0; i < 20; i++) {
        const t = mk(3, 1);
        invertFirst(t);
        assert(text(t) == "(((7)3(6))1((5)2(4)))");
        invertLast(t);
        assert(text(t) == "(((4)2(5))1((6)3(7)))");
        cutBelow(t);
        assert(text(t) == "((2)1(3))");

        const o = mkT(3, 1);
        invertT(o);
        assert(textT(o) == "(((7)3(6))1((5)2(4)))");
        invertT2(o);
        assert(textT(o) == "(((4)2(5))1((6)3(7)))");

        const k = mkK(5);
        prune(k, 2);
        assert(count(k) == 7);

        const tree = new Tree();
        tree.root = mk(3, 1);
        tree.invert(tree.root);
        assert(tree.seen == 7 && text(tree.root) == "(((7)3(6))1((5)2(4)))");
    }

    print("done.");
}
