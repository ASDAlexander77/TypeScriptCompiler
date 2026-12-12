// -mm=own --own-fallback=count: a global's value given to a function that keeps it in a field, the global then given a new
// value: the keeper is given a count of its own, as under rc, and the object it keeps outlives the global's value. Looped.
class C { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class H { c: C | null = null; }
let g = new C(1);
function keep(h: H, c: C) { h.c = c; }
function reset(i: number) { g = new C(i); }
function main() {
    let t: number = 0;
    const h = new H();
    for (let i = 0; i < 30000; i++) {
        keep(h, g);
        reset(i + 2);
        t += h.c!.x + h.c!.a.length;
    }
    print(t);
}
