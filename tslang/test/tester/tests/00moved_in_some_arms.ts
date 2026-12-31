// A local moved in several arms and not in another (#2862, refused by -mm=own): it is emptied where it is moved
class P { constructor(public s: string) {} }
class H { p: P | null = null; }

function text(r: P[]): string {
    let o = "";
    for (const x of r) o += x.s + " ";
    return o;
}

function plain(n: number): string {
    const r: P[] = [], q: P[] = [];
    let c = new P("a");
    if (n > 2) { r.push(c); } else if (n > 1) { q.push(c); }
    if (n < 1) { c = new P("n"); r.push(c); }
    return text(r) + "| " + text(q);
}

function afterLoop(n: number): string {
    const r: P[] = [], q: P[] = [];
    let c = new P("a");
    for (let i = 0; i < n; i++) { r.push(c); c = new P("b" + i); }
    if (n > 2) { r.push(c); } else if (n > 1) { q.push(c); }
    return text(r) + "| " + text(q);
}

function bySwitch(n: number): string {
    const r: P[] = [], q: P[] = [];
    let c = new P("a");
    for (let i = 0; i < n; i++) { r.push(c); c = new P("b" + i); }
    switch (n) { case 1: r.push(c); break; case 2: q.push(c); break; }
    return text(r) + "| " + text(q);
}

function inLoop(n: number): string {
    const r: P[] = [], q: P[] = [];
    let c = new P("a");
    for (let i = 0; i < n; i++) {
        if (i % 2) r.push(c); else q.push(c);
        c = new P("b" + i);
    }

    if (n > 3) return text(r) + "- " + text(q);
    r.push(c);
    return text(r) + "| " + text(q);
}

function someTurns(n: number): string {
    const r: P[] = [], q: P[] = [];
    let c = new P("a");
    for (let i = 0; i < n; i++) {
        if (i == 3) { q.push(c); c = new P("z"); } else if (i == 1) { r.push(c); c = new P("y"); }
    }

    if (n > 2) { r.push(c); } else if (n > 1) { q.push(c); }
    return text(r) + "| " + text(q);
}

function keep(h: H, p: P) { h.p = p; }

function byCall(n: number): string {
    const r: P[] = [];
    const h = new H();
    let c = new P("a");
    for (let i = 0; i < n; i++) { r.push(c); c = new P("b" + i); }
    if (n > 2) { keep(h, c); } else if (n > 1) { h.p = c; }
    return text(r) + (h.p ? h.p.s : "none");
}

function rows(n: number): number {
    const r: number[][] = [], q: number[][] = [];
    let c = [1];
    for (let i = 0; i < n; i++) {
        c.push(i);
        if (c.length > 2) { r.push(c); c = []; }
    }

    if (n > 2) r.push(c); else if (n > 1) q.push(c);
    return r.length * 10 + q.length;
}

function main() {
    for (let k = 0; k < 20; k++) {
        assert(plain(0) == "n | " && plain(1) == "| " && plain(2) == "| a " && plain(3) == "a | ");
        assert(afterLoop(0) == "| " && afterLoop(1) == "a | " && afterLoop(2) == "a b0 | b1 " && afterLoop(3) == "a b0 b1 b2 | ");
        assert(bySwitch(0) == "| " && bySwitch(1) == "a b0 | " && bySwitch(2) == "a b0 | b1 " && bySwitch(3) == "a b0 b1 | ");
        assert(inLoop(0) == "a | " && inLoop(3) == "b0 b2 | a b1 " && inLoop(4) == "b0 b2 - a b1 ");
        assert(someTurns(0) == "| " && someTurns(2) == "a | y " && someTurns(5) == "a z | y ");
        assert(byCall(1) == "a none" && byCall(2) == "a b0 b1" && byCall(3) == "a b0 b1 b2");
        assert(rows(0) == 0 && rows(1) == 0 && rows(2) == 11 && rows(6) == 30);
    }

    print("done.");
}
