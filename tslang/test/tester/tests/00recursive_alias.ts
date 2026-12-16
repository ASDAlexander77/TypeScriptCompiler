// #1556: a type alias names itself through an object type, and aliases name each other
type Node1 = { v: number, l?: Node1, r?: Node1 };
type Expr = { t: "num", v: number } | { t: "neg", e: Expr } | { t: "add", l: Expr, r: Expr };
type Chain = { v: number, next: Chain | null };
type Tree = { name: string, kids: Tree[] };
type Search = { v: number, l: Search, r: Search } | null;
type List<T> = { v: T, next?: List<T> };
type Wrapped<T> = { ok: true, v: T } | { ok: false, inner: Wrapped<T> };
type A = { b?: B, n: number };
type B = { a?: A, s: string };

function sum(t: Node1 | undefined): number { return t ? t.v + sum(t.l) + sum(t.r) : 0; }

function ev(e: Expr): number {
    switch (e.t) {
        case "num": return e.v;
        case "neg": return -ev(e.e);
        case "add": return ev(e.l) + ev(e.r);
    }
}

function count(t: Tree): number {
    let n = 1;
    for (const k of t.kids) n += count(k);
    return n;
}

function total(t: Search): number { return t === null ? 0 : t.v + total(t.l) + total(t.r); }

function depth<T>(r: Wrapped<T>): number { return r.ok ? 0 : 1 + depth(r.inner); }

function local(): number {
    interface Num { t: "num"; v: number }
    interface Add { t: "add"; l: Ex; r: Ex }
    type Ex = Num | Add;
    type Own = { v: number, next?: Own };
    const e: Ex = { t: "num", v: 4 };
    const o: Own = { v: 1, next: { v: 2 } };
    return (e.t === "num" ? e.v : 0) + o.next!.v;
}

function main() {
    assert(sum({ v: 1, l: { v: 2 }, r: { v: 3, l: { v: 4 } } }) == 10, "a tree");
    assert(ev({ t: "add", l: { t: "num", v: 1 }, r: { t: "neg", e: { t: "num", v: 3 } } }) == -2, "a union");
    let n: Chain | null = { v: 1, next: { v: 2, next: null } };
    let s: number = 0;
    while (n) {
        s += n.v;
        n = n.next;
    }

    assert(s == 3, "a list that ends in null");
    assert(count({ name: "a", kids: [{ name: "b", kids: [] }, { name: "c", kids: [] }] }) == 3, "an array of itself");
    const t: Search = { v: 3, l: { v: 1, l: null, r: { v: 2, l: null, r: null } }, r: { v: 5, l: null, r: null } };
    assert(total(t) == 11 && total(null) == 0, "an object or null");
    const l: List<number> = { v: 1, next: { v: 2 } };
    assert(l.next!.v == 2, "a generic alias");
    const w: Wrapped<number> = { ok: false, inner: { ok: true, v: 1 } };
    assert(depth(w) == 1, "a generic union");
    const a: A = { n: 1, b: { s: "q", a: { n: 2 } } };
    assert(a.b!.a!.n == 2 && a.b!.s == "q", "two that name each other");
    assert(local() == 6, "in a function");
    print("done.");
}
