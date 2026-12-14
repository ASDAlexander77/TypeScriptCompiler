// --own-fallback=count (#1420 review): a generator given a field read (`each(h.items)`) and stepped by its for-of is
// accepted, as plain own accepts it: the generator borrows that read, its `next` does not free it, and a local of
// the generator's (`.a` of its own for-of, a field of its state) is no keep of the parameter.
class C { v: number[] = []; constructor(public x: number) {} }
class H { items: number[] = [1, 2, 3]; }
function churn() { const junk: C[] = []; for (let i = 0; i < 64; i++) { const c = new C(999); c.v.push(99); junk.push(c); } }
function* each(a: number[]) { for (const v of a) { yield v; } }
function main() {
    let t: number = 0;
    for (let i = 0; i < 20000; i++) {
        const h = new H();
        for (const v of each(h.items)) { churn(); t += v; }
    }
    print(t);
}
