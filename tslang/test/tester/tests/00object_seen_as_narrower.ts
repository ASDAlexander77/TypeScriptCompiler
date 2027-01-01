// An object given as a type of fewer fields is the same block: its other fields, and what its methods capture, are
// given back with it (#2764).
type Named = { a: string };
type Counter = { next(): number, name(): string };

function wide(k: number) { const t = { a: "a" + k, b: "b" + k, c: [k, k + 1], d: { z: "z" + k } }; return t; }
function middle(k: number): { a: string, b: string } { return wide(k); }
function narrow(k: number): Named { return middle(k); }

function counter(k: number): Counter {
    let s = "s" + k;
    let i = k;
    return { next() { s = s + "!"; return i++; }, name() { return s; } };
}

function none(k: number): { n: number } { const t = { n: k, s: "s" + k, z: k * 1.5 }; return t; }

// (on wasm32 the record ends with 4 bytes of padding, which a copy of the whole record writes too)
function padded(k: number): { id: number } { const t = { id: k, name: "n" + k }; return t; }

function maybe(k: number): Named | undefined { if (k == 1) return undefined; const t = { a: "a" + k, b: "b" + k }; return t; }

function changed(k: number): Named {
    const t = { a: "a" + k, b: "b" + k };
    t.b = "r" + k;
    const n: Named = t;
    n.a = "q" + k;
    return n;
}

class Holder {
    n: Named;
    constructor(k: number) { this.n = narrow(k); }
    set(k: number) { this.n = narrow(k); }
}

let held: Named = { a: "g" };
function hold(k: number) { const t = { a: "a" + k, b: "b" + k }; held = t; }

function use(o: { next(): number }): number { return o.next() + o.next(); }

for (let i = 0; i < 3; i++) {
    assert(narrow(i).a == "a" + i);
    assert(middle(i).b == "b" + i);
    assert(wide(i).d.z == "z" + i);

    const c = counter(i);
    assert(c.next() == i && c.next() == i + 1);
    assert(c.name() == "s" + i + "!!");
    assert(use(counter(i)) == 2 * i + 1);

    assert(none(i).n == i);
    assert(padded(i).id == i);
    const pads: { id: number }[] = [{ id: i, ...{ name: "three" } }, { id: 2, ...{ name: "p" + i } }];
    assert(pads[0].id + pads[1].id == i + 2);
    const m = maybe(i);
    assert(i == 1 ? m === undefined : m!.a == "a" + i);
    assert(changed(i).a == "q" + i);

    const h = new Holder(i);
    h.set(i + 1);
    assert(h.n.a == "a" + (i + 1));
    hold(i);
    assert(held.a == "a" + i);

    const list: Named[] = [];
    list.push(narrow(1));
    list.push(narrow(2));
    list.pop();
    assert(list.length == 1);
}

print("done.");
