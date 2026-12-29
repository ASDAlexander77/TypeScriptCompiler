// What a test said of a field before a call still holds after it: the types go on, checked where they are read (#2678)
class D { v = 1; } type K = { k: string | number | null, p: D | null, o?: D };
function log() { console.log("log"); }
function f(o: K) {
    if (o.k === null) return;
    log();
    if (typeof o.k === "string") { console.log(o.k.length); } else { const n: number = o.k; console.log(n.toFixed(1)); }
    log();
    console.log(typeof o.k === "number" ? o.k + 1 : o.k.length);
    if (!o.p) return;
    log(); console.log(o.p.v); const d: D = o.p; console.log(d.v);
    if (!o.o) { console.log("no o"); return; }
    log(); console.log(o.o.v);
}
f({ k: 3, p: new D(), o: new D() }); f({ k: "abc", p: new D() }); f({ k: null, p: null }); f({ k: 1, p: null });
function g(o: K) { if (!o.p) return; const p = o.p; ch(o); console.log(o.p); console.log(o.p ? 1 : 2, p.v); if (o.p) { log(); } }
function ch(o: K) { o.p = null; }
g({ k: 1, p: new D() });
console.log("done.");
