// -mm=own --own-fallback=count: an object literal of values read out of parameters (a field, an element, a field of a field,
// a spread, a string beside an object, one value twice): rc's retain of the whole record is the count of each field, and the
// store of one takes no other (it was refused, #2825). Every value is read after churn() has reused anything freed too early.
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
class H {
    inner: S;
    constructor(i: number) { this.inner = new S(i); }
}
class Outer {
    h: H;
    constructor(i: number) { this.h = new H(i); }
}
type Todo = { title: string; owner: S; };
function churn() {
    const junk: S[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new S(999));
    }
}
function fieldOf(h: H) { return { x: h.inner }; }
function deepFieldOf(o: Outer) { return { x: o.h.inner, n: 1 }; }
function elementOf(a: S[]) { return { x: a[0], y: a[0] }; }
function spread(t: Todo) { return { ...t }; }
function spreadPart(t: Partial<Todo>) { const r = { ...t }; return r; }
function spreadAndField(t: Todo, h: H) { return { ...t, extra: h.inner }; }
type Partial<T> = { [P in keyof T]?: T[P] | undefined; };
function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        const h = new H(i);
        const a = fieldOf(h);
        const b = deepFieldOf(new Outer(i));
        const c = elementOf([new S(i)]);
        const d = spread({ title: "t" + i, owner: new S(i) });
        const e = spreadPart({ title: "u" + i, owner: new S(i) });
        const f = spreadAndField({ title: "w" + i, owner: new S(i) }, h);
        churn();
        total += a.x.v[0] + b.x.v[0] + c.x.v[0] + c.y.x + d.owner.v[0] + e.owner!.v[0] + f.owner.v[0] + f.extra.v[0] + h.inner.x;
        total += d.title.length + e.title!.length + f.title.length;
    }
    print(total);
}
