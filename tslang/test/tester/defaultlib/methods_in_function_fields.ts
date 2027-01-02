// Methods in fields of function types, and in some of a list's objects, with the library (#3112, #3088)
type Node1 = { v: number; next: Node1 | null; sum: () => number };
function node(v: number, next: Node1 | null): Node1 {
    return { v, next, sum() { return this.v + (this.next ? this.next.sum() : 0); } };
}

function nodes() {
    const n = node(1, node(2, node(3, null)));
    n.next!.v = 20;
    console.log(n.sum());
}

type P = { x: number; move?: (d: number) => void; log: () => string };
const k = 10;
const mk = (x: number): P => ({ x, move(d) { this.x += d * k; }, log() { return `x=${this.x}`; } });

function points() {
    const ps = [mk(1), mk(2)];
    ps.forEach((p, i) => p.move?.(i + 1));
    console.log(ps.map((p) => p.log()).join(" "));
    const m = new Map<string, P>();
    m.set("a", mk(5));
    m.get("a")!.move!(1);
    console.log(m.get("a")!.x);
    const copy = { ...ps[0] };
    copy.x = 100;
    console.log(copy.x, ps[0].log());
}

function lists() {
    const nested = [{ t: "x", kids: [{ k: 1 }], show() { return this.t + this.kids.length; } }, { t: "y", kids: [] }];
    for (const x of nested) console.log(x.show?.() ?? "no", x.t, x.kids.length);
    console.log(JSON.stringify(nested));
    const xs = [{ a: 3, b: "z" }, { a: 1 }, { a: 2, b: "x", c: 1.5 }];
    for (const x of xs) console.log(x.a, x.b ?? "-", x.c === undefined ? "u" : x.c);
    console.log(JSON.stringify(xs), xs.map((x) => x.c).join());
}

type T = { n: number; inc: () => Promise<number> };
async function later() {
    const t: T = { n: 1, async inc() { await null; return ++this.n; } };
    await t.inc();
    t.n += 10;
    console.log(await t.inc(), t.n);
}

nodes();
points();
lists();
later().then(() => console.log("done."));
