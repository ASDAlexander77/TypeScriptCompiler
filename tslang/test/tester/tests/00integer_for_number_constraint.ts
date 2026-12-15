// #1516: an integer is given where a generic's constraint says `number`, and is one there; an object's field is made a
// number where the object is, so the function changes that object and not a copy of it.
// #1515: a callback's parameter typed by a constraint that names another type parameter.
let log = "";

interface Named { n: number }

function scalar<M extends number>(m: M): M { let r: number = m; r = r + 0.5; assert(r == 2.5, "scalar"); return m; }

function either<M extends number | string>(m: M) { log += `${m};`; }

function change<M extends { n: number }>(m: M) { m.n = m.n + 0.5; }

function changeNamed<M extends Named>(m: M) { m.n = m.n + 0.5; }

function same<M extends { n: number }>(m: M): M { return m; }

function unrelated<M extends { s: string }>(m: M): string { return m.s; }

class Changer {
    change<M extends { n: number }>(m: M) { m.n = m.n + 0.5; }
}

function both<M extends { n: number, c: (x: number) => void }>(m: M) { m.c(m.n / 4); }

function first<T, M extends { c: (x: T) => void }>(t: T, m: M) { m.c(t); }

function last<T, M extends { c: (x: T) => void }>(m: M, t: T) { m.c(t); }

function main() {
    assert(scalar(2) / 4 == 0.5, "the argument returned");
    either(2);
    either("a");
    assert(log == "2;a;", "a union with number");

    const o = { n: 2 };
    change(o);
    assert(o.n == 2.5, "a type literal changes the object given");

    const a = { n: 2 };
    const alias = a;
    change(alias);
    assert(a.n == 2.5 && alias.n == 2.5, "through an alias");

    const i = { n: 2, z: "z" };
    changeNamed(i);
    assert(i.n == 2.5 && i.z == "z", "an interface changes the object given");

    const k = { n: 2 };
    new Changer().change(k);
    assert(k.n == 2.5, "a method changes the object given");

    const g = { n: 2, get() { return this.n; } };
    change(g);
    assert(g.n == 2.5 && g.get() == 2.5, "an object with a method");

    const r = same({ n: 2 });
    r.n = 7.5;
    assert(r.n == 7.5, "a literal given itself");

    const u = { s: "s", i: 5 };
    assert(unrelated(u) == "s" && u.i == 5, "a field the constraint does not name");

    log = "";
    both({ n: 2, c: (x) => { log += `${x};`; } });
    both({ n: 2, c: (x = 1) => { log += `${x};`; } });
    assert(log == "0.5;0.5;", "an integer beside a callback");

    log = "";
    first(7.5, { c: (x = 3) => { log += `${x};`; } });
    first(7.5, { c: (x) => { log += `${x};`; } });
    first("s", { c: (x = "q") => { log += `${x};`; } });
    last({ c: (x = 3) => { log += `${x};`; } }, 7.5);
    assert(log == "7.5;7.5;s;7.5;", "a constraint naming another type parameter");

    print("done.");
}
