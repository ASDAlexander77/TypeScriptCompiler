// -mm=own --own-fallback=count: a field's read given to the constructor of an object that borrows it (`new K(h.c!)`), the
// field then given a new value: the read is held until the exit, not given to the constructor as a count that the borrowing
// object never gives back (a leak of every round's object, found in review). Looped.
class C { a: number[] = []; constructor(public x: number) { for (let k = 0; k < 2000; k++) this.a.push(k); } }
class H { c: C | null = null; }
class K { constructor(public c: C) {} }
function main() {
    let t: number = 0;
    const h = new H();
    h.c = new C(0);
    for (let i = 0; i < 30000; i++) {
        const k = new K(h.c!);
        h.c = new C(i);
        t += k.c.a.length;
    }
    print(t);
}
