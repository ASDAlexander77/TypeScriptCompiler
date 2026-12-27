// A closure with a name given as another function type is an adapter over the same captures: under rc whatever holds it
// holds them (#2610: the box went with the closure it was made for, and the adapter read it freed).
class H { f: (() => number) | null = null; g: (a: number, b: number) => number = (a, b) => a; }
function ret(i: number): () => number { const s = "x" + i; const f = () => s.length; return f; }
function fewer(i: number): (a: number, b: number) => number { const s = "x" + i; const f = (a: number) => a + s.length; return f; }
function both(i: number): (() => number)[] { const s = ["x" + i, "y"]; const f = () => s.length; const o: (() => number)[] = []; o.push(f); o.push(f); o.push(f); return o; }
function store(h: H, i: number) { const s = "x" + i; const f = () => s.length; h.f = f; const g = (a: number) => a * s.length; h.g = g; return f(); }
function call(f: () => number) { return f() + f(); }
function twice(i: number) { const s = "x" + i; const f = () => s.length; return call(f) + call(f); }
function named(i: number): () => number { const s = "x" + i; const f = () => s.length; const g: () => number = f; return g; }
function lets(i: number): () => number { const s = "x" + i; const f = () => s.length; let g: () => number = () => 0; if (i % 2 == 0) g = f; return g; }
function threw(i: number): () => number { const s = "x" + i; const f = () => s.length; if (i == 1) throw "no"; return f; }
let G: () => number = () => 0;
function glob(i: number) { const s = "x" + i; const f = () => s.length; G = f; }
function text(xs: number[]) { let s = ""; for (const x of xs) s += (s ? "," : "") + x; return s; }
const want = ["2,3,4,2,4,8,2,2,2,2", "2,3,4,2,4,8,2,0,-1,2", "2,3,4,2,4,8,2,2,2,2"];
function main() {
    const h = new H();
    for (let i = 0; i < 3; i++) {
        const r = ret(i); const w = fewer(i); const b = both(i);
        store(h, i); glob(i);
        let t = 0; try { t = threw(i)(); } catch (e) { t = -1; }
        const got = [r(), w(1, 2), b[0]() + b[1](), h.f!(), h.g(2, 3), twice(i), named(i)(), lets(i)(), t, G()];
        assert(text(got) == want[i], "round " + i + ": " + text(got));
    }
    print("done.");
}
main();
