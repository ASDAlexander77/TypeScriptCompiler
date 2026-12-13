// -mm=own --own-fallback=count: an object literal whose box owns its fields, holding a value the function does not own
// (a parameter's value, a part of one): each such field keeps rc's count of it, taken where it is stored into the
// literal, and the box's release gives it back. Every value is read after churn() has reused anything freed too early.
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }
}

function churn() {
    const junk: S[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new S(999));
    }
}

interface W<p> {
    a: p;
}

// a generic arrow kept in a typed `const` (its type parameter is `any`): the literal holds the argument
const wrap: <p>(a: p) => W<p> = <p>(a: p): W<p> => ({ a });

function viaTypedConst(i: number) {
    const w = wrap(new S(i));
    churn();
    const n = wrap(i);
    return (<S>w.a).v[0] + <number>n.a;
}

type Partial<T> = { [P in keyof T]?: T[P] | undefined; };

interface Todo {
    title: string;
    owner: S;
}

// a spread of a parameter's fields into a returned literal
function update(todo: Todo, fields: Partial<Todo>) {
    return { ...fields };
}

function viaSpread(i: number) {
    const todo: Todo = { title: "t" + i, owner: new S(i) };
    const r = update(todo, { title: "x" + i, owner: new S(i + 1) });
    churn();
    return r.owner!.v[0] + r.title!.length;
}

interface M {
    p: S;
    items: number[];
}

// a parameter beside a fresh value
function mixed(p: S, i: number): M {
    return { p, items: [i] };
}

interface T2 {
    a: S;
    b: S;
}

// one parameter in two fields
function twice(p: S): T2 {
    return { a: p, b: p };
}

class H {
    inner: S;
    constructor(i: number) {
        this.inner = new S(i);
    }
}

interface X {
    x: S;
}

// a field of a parameter, the parameter freed by the caller after
function fieldOf(h: H): X {
    return { x: h.inner };
}

function viaFieldOf(i: number) {
    let m: X | undefined;
    {
        const h = new H(i);
        m = fieldOf(h);
    }
    churn();
    return m!.x.v[0];
}

// a throw between the literal and the return
function thrown(p: Partial<Todo>, i: number) {
    const r = { ...p };
    if (i % 3 == 0) {
        throw new S(i);
    }
    return r;
}

function viaThrow(i: number) {
    try {
        const r = thrown({ title: "a" + i, owner: new S(i) }, i);
        churn();
        return r.owner!.v[0];
    } catch (e) {
        churn();
        return (<S>e).x;
    }
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += viaTypedConst(i);
        total += viaSpread(i);
        const m = mixed(new S(i), i);
        churn();
        total += m.p.v[0] + m.items[0];
        const t = twice(new S(i));
        churn();
        total += t.a.x + t.b.v[0];
        total += viaFieldOf(i);
        total += viaThrow(i);
    }

    print(total);
}
