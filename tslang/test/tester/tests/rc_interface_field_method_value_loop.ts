// A function-typed interface property filled by a class method (`interface HasFn { fn: () => number }`, `class C { fn() }`),
// read as a value through the interface and kept past the object's other owners: the method value holds its object.
// Under rc it took no tag (its `this` comes out of the interface, of no known type), so it counted nothing and ran on a
// freed object; it takes the tag of what the interface shows from the interface's vtable, as a method does (USER DECISION
// 2026-12-13). Each value is read after churn() has reused anything freed too early.
interface HasFn {
    fn: () => number;
}

class C {
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }

    fn(): number {
        return this.x + this.v[0];
    }
}

function churn() {
    const junk: C[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new C(999));
    }
}

function viaInterface(o: HasFn) {
    return o.fn;
}

function makeC(i: number): HasFn {
    return new C(i);
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        const f = viaInterface(makeC(i));
        churn();
        total += f();
    }

    print(total);
}
