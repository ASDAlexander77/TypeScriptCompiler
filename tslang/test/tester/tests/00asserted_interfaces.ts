// an interface asserted to be another, or an object type, is the same object (#3122, #3123)
interface S { name: string, tag?: string, n?: number }
interface Q { name: string, tag: string, n: number }

class C implements S {
    name = "n" + 1;
    tag?: string = "t" + 1;
    n?: number = 3;
}

function read(q: Q) {
    return q.name + q.tag + q.n;
}

function change(q: Q) {
    q.n = q.n + 1;
    q.tag = q.tag + "!";
    q.name = "m" + 1;
}

function asInterface(s: S) {
    assert(read(s as Q) === "n1t13");
    change(s as Q);
    const y = s as Q;
    assert(s.n === 4 && s.tag === "t1!" && s.name === "m1" && y.n === 4);
    y.tag += "?";
    y.n++;
    assert(s.tag === "t1!?" && s.n === 5);
}

function asObject(s: S) {
    (s as Required<S>).n = 5;
    (s as Required<S>).tag += "x";
    assert(s.n === 5 && s.tag === "t1x");
    const r = s as { name: string, n: number };
    r.n *= 2;
    r.name = "k" + 1;
    assert(s.n === 10 && s.name === "k1" && r.n === 10);
}

function notThereBefore() {
    const s: S = { name: "n" + 1 };
    const y = s as Required<S>;
    y.tag = "u" + 1;
    y.n = 7;
    assert(s.tag === "u1" && s.n === 7);
}

interface P { name: string, k: number }

function ofOtherOrder() {
    const s: P = { name: "n" + 1, k: 1 };
    const y = s as { k: number };
    y.k = 4;
    const z = s as { k: number, name: string };
    z.name = "zz" + 1;
    assert(s.k === 4 && s.name === "zz1" && z.k === 4);
}

class Holder {
    s: S = { name: "n" + 1, tag: "t" + 1 };
    set(v: string) { (this.s as Required<S>).tag = v; }
    get() { return (this.s as Required<S>).tag; }
}

function main() {
    for (let i = 0; i < 3; i++) {
        asInterface(new C());
        asInterface({ name: "n" + 1, tag: "t" + 1, n: 3 });
        asObject(new C());
        asObject({ name: "n" + 1, tag: "t" + 1, n: 3 });
        notThereBefore();
        ofOtherOrder();
        const h = new Holder();
        h.set("w" + 2);
        assert(h.get() === "w2" && h.s.tag === "w2");
    }

    print("done.");
}
