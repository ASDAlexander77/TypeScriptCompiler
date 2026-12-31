// A local moved and given a new value in a loop, then moved on some paths only: the last row, group or word (#2861, refused by
// -mm=own)
class P { constructor(public s: string) {} }
type Q = { s: string };

function rows(n: number): string[][] {
    const out: string[][] = [];
    let row: string[] = [];
    for (let i = 0; i < n; i++) {
        row.push("c" + i);
        if (i % 3 == 2) { out.push(row); row = []; }
    }
    if (row.length) { out.push(row); }
    return out;
}

function groups(n: number): P[] {
    const out: P[] = [];
    let last: P | null = null;
    for (let i = 0; i < n; i++) {
        if (i % 2 == 0) { if (last) out.push(last); last = new P("g" + i); }
    }
    if (last) { out.push(last); }
    return out;
}

function late(n: number): Q[] {
    const out: Q[] = [];
    let q: Q = { s: "q" + n };
    for (let i = 0; i < n; i++) {
        if (i % 2) { out.push(q); }
        q = { s: "q" + i };
        if (i == 4) return out;
    }
    if (n > 2) { out.push(q); } else { out.push({ s: "none" }); }
    return out;
}

function mayThrow(i: number): number { if (i == 5) throw 1; return i; }

function thrown(n: number): number {
    const out: P[] = [];
    try {
        let p = new P("t" + n);
        for (let i = 0; i < n; i++) { out.push(p); p = new P("t" + i); mayThrow(i); }
        if (n > 2) { mayThrow(n); out.push(p); }
    } catch {
        return -out.length;
    }
    return out.length;
}

function main() {
    for (let k = 0; k < 20; k++) {
        const r = rows(7);
        assert(r.length == 3 && r[0].length == 3 && r[2].length == 1 && r[2][0] == "c6");
        assert(rows(6).length == 2 && rows(0).length == 0);

        const g = groups(5);
        assert(g.length == 3 && g[0].s == "g0" && g[2].s == "g4");
        assert(groups(0).length == 0);

        let text = "";
        for (const q of late(4)) text += q.s + " ";
        assert(text == "q0 q2 q3 ", text);
        assert(late(1).length == 1 && late(9).length == 2);

        assert(thrown(2) == 2 && thrown(4) == 5 && thrown(5) == -5 && thrown(8) == -6);
    }

    print("done.");
}
