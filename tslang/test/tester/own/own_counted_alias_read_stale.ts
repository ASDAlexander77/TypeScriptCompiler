// Accepted under -mm=own since TSLANG 224 (USER RULING 11-28): `let x: C;` declared without a value owns what it is
// given, so `x = t` of a read of `h.c` takes a reference of its own (rc's retain before the store, kept), and the
// later rounds read it after `h.c = new C(...)` freed the field's. It was an error: `x` owned nothing and borrowed
// `h.c`, which the overwrite destroyed.
class C {
    v: number[] = [];
    constructor(public x: number) {}
}

function churn() {
    const junk: C[] = [];
    for (let i = 0; i < 64; i++) {
        const c = new C(999);
        c.v.push(99);
        junk.push(c);
    }
}

class H {
    c: C = new C(0);
}

function main() {
    const h = new H();
    h.c = new C(5);
    let x: C;
    for (let i = 0; i < 3; i++) {
        const t = h.c;
        if (i == 0) {
            x = t;
        } else {
            print(x.x);
        }

        h.c = new C(i + 10);
        churn();
    }
}
