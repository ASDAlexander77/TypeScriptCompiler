// A step to the next node, in each spelling, of a field and of a local that owns the list (#2866, refused by -mm=own)
class Item { constructor(public v: number, public next: Item | null) {} }
class Opt { constructor(public v: number, public next?: Opt) {} }
type Lit = { v: number; next: Lit | null };

function make(n: number): Item {
    let h: Item = new Item(0, null);
    for (let i = 1; i < n; i++) h = new Item(i, h);
    return h;
}

function text(e: Item | null): string {
    let r = "";
    while (e) { r += e.v + " "; e = e.next; }
    return r;
}

class List {
    h: Item | null = null;
    byCondition() { this.h = this.h ? this.h.next : null; }
    byChain() { this.h = this.h?.next ?? null; }
    byAnd() { this.h = this.h && this.h.next; }
    byIf() { if (this.h) this.h = this.h.next; }
}

class OptList {
    h?: Opt;
    step() { this.h = this.h?.next; }
    byCondition() { this.h = this.h ? this.h.next : undefined; }
}

function fields() {
    const l = new List();
    l.h = make(6);
    l.byCondition(); l.byChain(); l.byAnd(); l.byIf();
    assert(text(l.h) == "1 0 ");
    l.byChain(); l.byCondition();
    assert(l.h == null);
    l.byCondition(); l.byChain(); l.byAnd(); l.byIf();
    assert(l.h == null);

    const o = new OptList();
    o.h = new Opt(1, new Opt(2, new Opt(3)));
    o.step(); o.byCondition();
    assert(o.h!.v == 3);
    o.step(); o.step(); o.byCondition();
    assert(o.h == undefined);
}

function locals() {
    let h: Item | null = make(5);
    h = h.next;
    h = h ? h.next : null;
    h = h?.next ?? null;
    assert(text(h) == "1 0 ");
    let s = 0;
    while (h) { s = s * 10 + h.v; h = h.next; }
    assert(s == 10 && h == null);

    let lit: Lit | null = null;
    for (let i = 0; i < 5; i++) lit = { v: i, next: lit };
    while (lit && lit.v > 2) lit = lit.next;
    assert(lit!.v == 2);
}

// a local that walks what another owns takes nothing
function walks() {
    const a = make(3);
    const b = a;
    let p: Item | null = b;
    while (p) p = p.next;
    let q: Item | null = make(4);
    let r: Item | null = q;
    r = r.next;
    const l = new List();
    l.h = make(3);
    let w = l.h;
    w = w.next!;
    assert(text(a) == "2 1 0 " && text(q) == "3 2 1 0 " && r!.v == 2 && w.v == 1 && text(l.h) == "2 1 0 ");
}

function main() {
    for (let k = 0; k < 20; k++) { fields(); locals(); walks(); }
    print("done.");
}
