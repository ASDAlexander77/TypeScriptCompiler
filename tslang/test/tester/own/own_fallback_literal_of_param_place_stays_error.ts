// -mm=own --own-fallback=count still rejects: an object literal whose box owns its fields, holding a value read out of a
// parameter (a field, an element, a call's result that borrows it) rather than the parameter itself. The fallback for a
// borrow stored already counts such a store; keeping the literal's whole-record retain as well counted the field twice,
// and leaked one object per call (flat under rc, growing under the flag).
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) { this.v.push(x); }
}
class H {
    inner: S;
    constructor(i: number) { this.inner = new S(i); }
}
function first(a: S[]) { return a[0]; }
type Partial<T> = { [P in keyof T]?: T[P] | undefined; };
interface Todo { title: string; owner: S; }
function fieldOf(h: H) { return { x: h.inner }; }
function elementOf(a: S[]) { return { x: a[0] }; }
function resultOf(a: S[]) { return { y: first(a) }; }
function spreadAndField(a: Partial<Todo>, t: Todo) { return { ...a, extra: t.owner }; }
function main() {
    let total = 0;
    for (let i = 0; i < 100; i++) {
        const h = new H(i);
        total += fieldOf(h).x.v[0];
        const a = [new S(i)];
        total += elementOf(a).x.x + resultOf(a).y.x;
        const t: Todo = { title: "t", owner: new S(i) };
        total += spreadAndField({ title: "a" }, t).extra.x;
    }
    print(total);
}
