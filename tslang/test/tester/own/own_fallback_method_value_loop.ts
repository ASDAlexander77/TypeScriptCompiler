// -mm=own --own-fallback=count: a method value of a class object that plain own refuses - stored twice, used after its
// object is kept elsewhere, passed as a callback beside its object, held in a `let` - is counted as rc counts it: it
// carries its object's tag, and each of rc's retains of it is an extra owner of the object. Each value is read after
// churn() has reused anything freed too early.
class V {
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }

    get(): number {
        return this.x + this.v[0];
    }
}

class H {
    f: () => number = () => 0;
    g: () => number = () => 0;
}

// a method value stored in a field of its own object: weak, as under rc (USER RULING 2026-11-30)
class S {
    fn: () => number;
    constructor(public x: number) {
        this.fn = this.m;
    }

    m(): number {
        return this.x;
    }
}

function churn() {
    const junk: V[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new V(999));
    }
}

function callWith(f: () => number, o: V) {
    churn();
    return f() + o.x;
}

// stored twice
function storedTwice(i: number) {
    const h = new H();
    const v = new V(i);
    h.f = v.get;
    h.g = v.get;
    churn();
    return h.f() + h.g();
}

// used after its object is kept elsewhere
function usedAfter(i: number) {
    const keep: V[] = [];
    const v = new V(i);
    const f = v.get;
    keep.push(v);
    churn();
    return f() + keep[0].x;
}

// passed as a callback beside its object
function callback(i: number) {
    const c = new V(i);
    return callWith(c.get, c);
}

// held in a `let`, given a second method value
function inLet(i: number) {
    const keep: V[] = [];
    let m: () => number = new V(0).get;
    const v = new V(i);
    m = v.get;
    keep.push(v);
    churn();
    return m() + keep.length;
}

// stored in a field of its own object: must neither leak (a cycle) nor free the object early
function selfField(i: number) {
    const s = new S(i);
    const f = s.fn;
    churn();
    return f() + s.fn() + s.x;
}

// used after its object is kept elsewhere, with a throw
function thrown(i: number) {
    let r = 0;
    try {
        const keep: V[] = [];
        const v = new V(i);
        const f = v.get;
        keep.push(v);
        if (i % 3 == 0) throw new V(7);
        churn();
        r = f() + keep[0].x;
    } catch (e) {
        r = 1;
    }

    return r;
}

interface IG {
    get(): number;
}

interface IFace {
    val: number;
    print(): number;
}

function mkV(i: number): IG {
    return new V(i);
}

// a method read through an interface, the interface gone before the method value is called
function throughInterface(i: number) {
    let c = mkV(0).get;
    {
        const ig: IG = mkV(i);
        c = ig.get;
    }
    churn();
    return c();
}

// a method read through an interface, returned
function via(o: IG) {
    return o.get;
}

function interfaceReturned(i: number) {
    const f = via(mkV(i));
    churn();
    return f();
}

// an object literal's method through its interface
function literalMethod(i: number) {
    const a: IFace = {
        val: i,
        print() {
            return this.val;
        },
    };
    const mt = a.print;
    churn();
    return mt() + a.print();
}

// a method of a borrowing record (an object literal whose field borrows a local), read through its interface and kept
// past the local's new value, and returned past the local: the local is counted with it, so the record holds it
interface IR {
    w: V;
    sum(): number;
}

function recordMethod(i: number) {
    let w = new V(i);
    const r: IR = {
        w: w,
        sum() {
            return this.w.x + this.w.v[0];
        },
    };
    const h = new H();
    h.f = r.sum;
    const k = w.x;
    w = new V(0);
    churn();
    return h.f() + k;
}

function recordMethodReturned(i: number): () => number {
    const w = new V(i);
    const r: IR = {
        w: w,
        sum() {
            return this.w.x + this.w.v[0];
        },
    };
    const f = r.sum;
    const k = w.x;
    return f;
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += storedTwice(i) + usedAfter(i) + callback(i) + inLet(i) + selfField(i) + thrown(i);
        total += throughInterface(i) + interfaceReturned(i) + literalMethod(i) + recordMethod(i);
        const rf = recordMethodReturned(i);
        churn();
        total += rf();
    }

    print(total);
}
