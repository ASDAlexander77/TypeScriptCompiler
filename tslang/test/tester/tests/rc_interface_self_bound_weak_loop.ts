// A method read through an interface (`o.get`), or a function-typed interface property's value bound to the interface's
// object (`o.fn`), stored into a field of the object the interface shows (`d.keep = o.get`): under rc it carries the
// object's tag (the interface's vtable's), so the field held the object - a cycle, never freed. It holds its object
// weakly, as a class's method stored into a field of its own object does (USER RULING 2026-11-30). Looped, each object
// with a big array, so a leak shows as growth.
interface I {
    fn: () => number;
}

interface IG {
    get(): number;
}

class D {
    keep: () => number = () => 0;
    v: number[] = [];
    constructor(public x: number) {
        for (let k = 0; k < 100; k++) {
            this.v.push(k);
        }
    }

    fn(): number {
        return this.x + this.v[1];
    }

    get(): number {
        return this.x + this.v[2];
    }
}

function viaProperty(i: number) {
    const d = new D(i);
    const o: I = d;
    d.keep = o.fn;
    return d.keep();
}

function viaMethod(i: number) {
    const d = new D(i);
    const o: IG = d;
    d.keep = o.get;
    return d.keep();
}

// ...and one kept elsewhere too: it still runs on its object while the object lives
function keptElsewhere(i: number) {
    const d = new D(i);
    const o: IG = d;
    d.keep = o.get;
    const g = d.keep;
    return g() + d.x;
}

function churn() {
    const junk: D[] = [];
    for (let k = 0; k < 8; k++) {
        junk.push(new D(999));
    }
}

// ...but stored into a field of another object it still holds its own: the object lives after its other owners go
function otherObject(i: number) {
    const e = new D(0);
    {
        const d = new D(i);
        const o: IG = d;
        e.keep = o.get;
    }
    churn();
    return e.keep();
}

function main() {
    let total = 0;
    for (let i = 0; i < 200000; i++) {
        total += viaProperty(i) + viaMethod(i) + keptElsewhere(i) + otherObject(i);
    }

    print(total);
}
