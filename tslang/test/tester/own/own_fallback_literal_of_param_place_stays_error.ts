// -mm=own --own-fallback=count still rejects: an object literal whose box owns its fields, holding what a call gives out of
// a parameter (`first(a)`), a value read out of a parameter before a call that may replace it, or a parameter itself beside
// a part of one - the callers give up an argument the literal keeps, so its count is there already, and the whole record's
// would leak one object per call. A literal of parts alone is counted (own_fallback_literal_of_param_place_loop.ts).
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
class H {
    inner: S;
    constructor(i: number) { this.inner = new S(i); }
    replace() { this.inner = new S(7); return 1; }
}
function first(a: S[]) { return a[0]; }
type Todo = { title: string; owner: S; };
function resultOf(a: S[]) { return { y: first(a) }; }
function replaced(h: H) { return { x: h.inner, n: h.replace() }; }
function wholeAndPart(t: Todo) { return { ...t, all: t }; }
function wholeAndOther(t: Todo, h: H) { return { t, x: h.inner }; }
function main() {
    let total = 0;
    for (let i = 0; i < 100; i++) {
        const a = [new S(i)];
        total += resultOf(a).y.x + replaced(new H(i)).x.x;
        total += wholeAndPart({ title: "t", owner: new S(i) }).all.owner.x;
        total += wholeAndOther({ title: "t", owner: new S(i) }, new H(i)).x.x;
    }
    print(total);
}
