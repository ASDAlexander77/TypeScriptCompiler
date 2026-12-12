// -mm=own --own-fallback=count: a global's value given to a function that pushes it, the global then given a new value:
// the keeper is given a count of its own, as under rc. Looped.
class C { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
let g = new C(1);
function keep(a: C[], c: C) { a.push(c); }
function reset(i: number) { g = new C(i); }
function main() {
    let t: number = 0;
    for (let i = 0; i < 30000; i++) {
        const a: C[] = [];
        keep(a, g);
        reset(i + 2);
        t += a[0].x + a[0].a.length;
    }
    print(t);
}
