// #2414: a second name for a local that borrows, `const y = os[0].m; const x = y`, borrows the same under -mm=own; and
// #2415: what a method called through a local that holds a call's lent result replaces is not read after it is freed

type int = TypeOf<1>;

class Item {
    m: int[] = make(7);
    next: Item | null = null;
    same() {
        return this.m;
    }
    replace() {
        this.m = make(30);
    }
}

class Holder {
    item: Item = new Item();
    get() {
        return this.item;
    }
}

function make(v: int) {
    const a: int[] = [];
    a.push(v);
    a.push(v + 1);
    a.push(v + 2);
    return a;
}

// blocks of the sizes freed before, so that a read of a freed one gives 77
function churn() {
    const all: int[][] = [];
    for (let i = 0; i < 2000; i++) {
        all.push(make(77));
    }
    return all.length;
}

function same(a: int[]) {
    return a;
}

function first(a: int[]) {
    const b = a;
    const c = b;
    return c[0];
}

function names(os: Item[]) {
    // of an element's field
    const y = os[0].m;
    const x = y;
    let w = x;
    churn();
    assert(x[0] == 7 && w[1] == 8 && y.length == 3);

    // of a call's result
    const r = os[0].same();
    const s = r;
    const t = same(s);
    churn();
    assert(s[0] == 7 && t[2] == 9 && first(s) == 7);

    // of one of two places
    const either = os.length > 5 ? os[1].m : os[0].m;
    const e = either;
    churn();
    assert(e[0] == 7 && either[1] == 8);

    // in blocks and rounds of their own
    for (const o of os) {
        const a = o.same();
        const b = a;
        if (a.length > 0) {
            const c = a;
            churn();
            assert(b[0] == 7 && c[1] == 8);
        }
    }

    // assigned another borrow after
    let v = y;
    assert(v[0] == 7);
    v = os[1].m;
    churn();
    assert(v[2] == 9);
}

function replaced(os: Item[]) {
    // what they name is replaced while they are read
    const y = os[0].m;
    const x = y;
    os[0].m = make(40);
    churn();
    assert(x[0] == 7 && y[1] == 8 && os[0].m[0] == 40);

    const r = os[1].m;
    const s = r;
    os[1].replace();
    churn();
    assert(s[0] == 7 && r[1] == 8 && os[1].m[0] == 30);
}

function throughLocals() {
    const h = new Holder();
    const y = h.get();
    let x = y;
    const z = y.m;
    x.replace();
    churn();
    assert(z[0] == 7 && h.item.m[0] == 30);

    const h2 = new Holder();
    let g = h2.get();
    const z2 = h2.item.m;
    g.replace();
    churn();
    assert(z2[1] == 8 && h2.item.m[1] == 31);

    // ...given it by an assignment
    const h3 = new Holder();
    const other = new Holder();
    let a = other.get();
    a = h3.get();
    const z3 = h3.item.m;
    a.replace();
    churn();
    assert(z3[2] == 9 && other.item.m[0] == 7 && h3.item.m[2] == 32);
}

function main() {
    const os: Item[] = [];
    os.push(new Item());
    os.push(new Item());
    names(os);
    replaced(os);
    throughLocals();
    print("done.");
}

main();
