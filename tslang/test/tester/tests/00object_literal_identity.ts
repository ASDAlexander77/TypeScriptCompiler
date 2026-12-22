// Object literals are references (docs/superpowers/specs/2026-12-11-object-literal-references-design.md,
// GitHub #1205, #1206): a pure-data object literal and a value of an object type are one object, which every
// holder refers to - as in JavaScript. Tuples (`[x: number]`) stay values. Stage 2: a literal given an object type is the
// object (an untyped literal stays a tuple until stage 3); -mm=own keeps object types as values until stage 4.

type P = { x: number };

function bump(p: P) {
    p.x = p.x + 10;
}

function same(a: P, b: P) {
    return a === b;
}

function make(x: number): P {
    return { x: x };
}

class Holder {
    p: P = { x: 0 };
}

function main() {
    // identity
    const o: { a: number } = { a: 1 };
    assert(o === o);
    const o2 = o;
    assert(o2 === o);
    assert(!(o !== o2));
    const o3: { a: number } = { a: 1 };
    assert(o3 !== o);

    // aliasing through locals
    const q: P = { x: 2 };
    const r = q;
    r.x = 5;
    assert(q.x == 5);

    // through a call
    bump(q);
    assert(r.x == 15);
    assert(same(q, r));
    assert(!same(q, make(15)));

    // through an array
    const ps: P[] = [];
    ps.push(q);
    ps[0].x = 20;
    assert(q.x == 20);
    const first = ps[0];
    assert(first === q);

    // through a field
    const h = new Holder();
    h.p = q;
    h.p.x = 30;
    assert(q.x == 30);

    // a method changing `this`, seen through another holder (TSLANG 268)
    type Bumper = { x: number, bump(): void };
    const bs: Bumper[] = [];
    for (let i = 0; i < 3; i++) bs.push({ x: <number>i, bump() { this.x = this.x + 10; } });
    const b = bs[2];
    b.bump();
    assert(b.x == 12);
    assert(bs[2].x == 12);

    // spread makes a new object
    const copy: P = { ...q };
    assert(copy !== q);
    copy.x = 99;
    assert(q.x == 30);

    // a tuple stays a value: a copy to write to is made as one (`let u = t; u[0] = 7` is an error, #2395)
    const t: [x: number, y: number] = [1, 2];
    let u: [x: number, y: number] = [...t];
    u[0] = 7;
    assert(t[0] == 1 && u[0] == 7);

    print("done.");
}
