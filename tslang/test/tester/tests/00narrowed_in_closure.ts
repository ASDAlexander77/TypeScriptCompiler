// a variable a closure captures and assigns, narrowed by the closure (#2771), without a member and null (#2778), and
// an object that may be null spread after a test (#2772).
type P = { a: number, b?: string };

function pair() {
    let last: [number, string] | null = null;
    const c = (a: number, b: string) => { last = [a, b]; let r = ""; if (last) { const [x, y] = last; r = y + x + last[0] + last.length; } return r; };
    const d = () => { const was = last != null; last = null; return was; };
    return { c, d };
}
const p = pair();
assert(p.c(1, "x") == "x112");
assert(p.d() && !p.d());

function union() {
    let v: number[] | string = "";
    const c = (a: number) => { v = [a, 2]; let n: number = 0; if (typeof v !== "string") n += v[0]; if (typeof v === "object") n += v[1]; if (Array.isArray(v)) n += v.length; return n; };
    return c;
}
assert(union()(5) == 9);

function nullable() {
    let v: number[] | string | null = null;
    const set = (k: number) => { if (k == 0) v = null; else if (k == 1) v = "text"; else v = [k, 7]; };
    const first = () => { if (typeof v !== "string" && v) { const [x, y] = v; return x + y; } return -1; };
    const other = () => { if (v && typeof v !== "string") return v.length; return -1; };
    return { set, first, other };
}
const n = nullable();
for (let i = 0; i < 9; i++) {
    const k = i % 3;
    n.set(k);
    assert(n.first() == (k == 2 ? 9 : -1));
    assert(n.other() == (k == 2 ? 2 : -1));
}

function byTest(o: P | null): number { if (o) { const q = { ...o, z: 1 }; return q.a + q.z; } return -1; }
function byNull(o: P | null): number { if (o !== null) { const q = { ...o, z: 1 }; return q.a + q.z; } return -1; }
function byReturn(o: P | null): number { if (!o) return -1; const q: P = { ...o, a: 2 }; return q.a; }
function byUndefined(o: P | undefined): number { if (o) { const q = { ...o, z: 1 }; return q.a + q.z; } return -1; }
assert(byTest({ a: 1.5 }) == 2.5 && byTest(null) == -1);
assert(byNull({ a: 1.5 }) == 2.5 && byNull(null) == -1);
assert(byReturn({ a: 1.5 }) == 2 && byReturn(null) == -1);
assert(byUndefined({ a: 1.5 }) == 2.5 && byUndefined(undefined) == -1);
class Holder { o: P | null = null; }
function ofField(h: Holder): number { if (h.o) { const q = { ...h.o, z: 1 }; return q.a + q.z; } return -1; }
const h = new Holder();
assert(ofField(h) == -1);
h.o = { a: 1.5 };
assert(ofField(h) == 2.5);
const top: P | null = h.o;
if (top) { const q = { ...top, z: 2 }; assert(q.a + q.z == 3.5); }
print("done.");
