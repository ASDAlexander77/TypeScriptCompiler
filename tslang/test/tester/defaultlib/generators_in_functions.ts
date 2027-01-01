// Generators declared in a function, of a declared type, that read or write its variables (#3028)
{
    function r() { let s = 1; function* h(): Generator<number> { yield s; } for (const x of h()) console.log(x); } r();
}
{
    function r() { let s = 1; function* h() { yield s; } for (const x of h()) console.log(x); } r();
}
{
    function r() { let s = 1; const h = function* () { yield s; }; for (const x of h()) console.log(x); } r();
}
{
    function r() { let s = 1; function* h(): Generator<number> { yield s; } const g = h(); console.log(g.next().value); } r();
}
{
    function r(s: number) { function* h(): Generator<number> { yield s; } for (const x of h()) console.log(x); } r(3);
}
{
    function r() { const s = [1, 2]; function* h(): Generator<number> { for (const q of s) yield q; } console.log([...h()].join()); } r();
}
{
    function r() { let s = 1; function* h(): Generator<number> { s++; yield s; } for (const x of h()) console.log(x); console.log(s); } r();
}
{
    function r() { let s = 1; function* h(): IterableIterator<number> { yield s; } for (const x of h()) console.log(x); } r();
}
{
    function r() { let s = 1; function* h(n: number): Generator<number> { yield s + n; } for (const x of h(2)) console.log(x); } r();
}
{
    class C { k = 5; go() { const t = this.k; function* h(): Generator<number> { yield t; } return [...h()].join(); } } console.log(new C().go());
}
{ let s = 1; function* h(): Generator<number> { yield s; } for (const x of h()) console.log(x); }
{
    function r() { function* h(n: number): Generator<number> { yield n; } for (const x of h(2)) console.log(x); } r();
}
{
    function r() { type T = { v: number; l?: T; r?: T }; const t: T = { v: 2, l: { v: 1 }, r: { v: 3 } }; let c = 0; function* walk(n: T): Generator<number> { c++; if (n.l) yield* walk(n.l); yield n.v; if (n.r) yield* walk(n.r); } console.log([...walk(t)].join(), c); } r();
}
{
    function r() { type T = { v: number; l?: T }; const t: T = { v: 2, l: { v: 1 } }; function* walk(n: T): Generator<number> { if (n.l) yield* walk(n.l); yield n.v; } console.log([...walk(t)].join()); } r();
}
{
    function r() { let s = 1; function* a(): Generator<number> { yield s; } function* b(): Generator<number> { yield* a(); yield s + 1; } console.log([...b()].join()); } r();
}
{
    function r() { let s = 1; function* b(): Generator<number> { yield* a(); yield s + 1; } function* a(): Generator<number> { yield s; } console.log([...b()].join()); } r();
}
{
    function r(k: number) { const names = ["a", "b"]; function* p(): Generator<string, void, unknown> { for (const n of names) for (let i = 0; i < k; i++) yield n + i; } const out: string[] = []; for (const q of p()) out.push(q); return out; } console.log(r(2).join(), r(1).join());
}
{
    function r() { let s = 1; function* h(): Generator<number> { yield s; } return h; } const f = r(); console.log([...f()].join());
}
{
    function r() { let s = 0; function* ids(): Generator<number> { while (true) yield ++s; } const g = ids(); const next = () => g.next().value; return [next(), next(), s]; } console.log(r().join());
}
{
    class C { items = [1, 2]; *all(): Generator<number> { const self = this; function* in2(): Generator<number> { for (const i of self.items) yield i * 2; } yield* in2(); } } console.log([...new C().all()].join());
}
console.log("done.");
