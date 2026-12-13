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

interface P2<p> {
    a: p;
    b: p;
}

// one argument in two fields of a literal made by a generic arrow kept in a typed `const`
const pair: <p>(a: p) => P2<p> = <p>(a: p): P2<p> => ({ a, b: a });

function viaPair(i: number) {
    const p = pair(new S(i));
    churn();
    return (<S>p.a).x + (<S>p.b).v[0];
}

// a parameter given whole as a field of an inferred object result
function whole(p: S) {
    return { p };
}

function viaWhole(i: number) {
    const s = new S(i);
    const w = whole(s);
    churn();
    return w.p.v[0] + s.x;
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
        total += viaPair(i);
        total += viaWhole(i);
        total += viaThrow(i);
    }

    print(total);
}
