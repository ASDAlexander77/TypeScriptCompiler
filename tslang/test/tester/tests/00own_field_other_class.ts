// #2582: a field at one position, of one type, in two classes apart is two places. A callee's store into a field of its
// own class frees what that field held, which is not what a field of another class holds: the borrow of the other
// class's field stays.
class Dev {
    constructor(public handle: int) {}
}

@final
class Prof {
    private own: Dev | null = null;
    init(device: Dev) { this.own = new Dev(device.handle + 1); }
    get handle() { return this.own ? this.own.handle : -1; }
}

class Sample {
    private device: Dev | null = null;
    private prof: Prof = new Prof();
    initialize(): int {
        const device = new Dev(7);
        this.device = device;
        // `device` borrows `this.device` now; `init` overwrites `Prof.own`, at the same position, of the same type
        this.prof.init(device);
        this.prof.init(device);
        return device.handle + this.prof.handle;
    }
}

// a class not @final, and the store made by a function, not a method
class Cache {
    slot: Dev | null = null;
}

function refill(cache: Cache, from: Dev) {
    cache.slot = new Dev(from.handle * 2);
}

class Owner {
    slot: Dev | null = new Dev(21);
    cache = new Cache();
    run(): int {
        const d = this.slot!;
        refill(this.cache, d);
        refill(this.cache, d);
        return d.handle + this.cache.slot!.handle;
    }
}

// the store in this function's own body, into another class's field
class Left { item: Dev | null = new Dev(3); }
class Right { item: Dev | null = new Dev(4); }

function swapIn(left: Left, right: Right): int {
    const kept = left.item!;
    right.item = new Dev(40);
    return kept.handle + right.item!.handle;
}

// a field of a base class, written through a class apart from the borrowed one's
class Base { part: Dev | null = new Dev(5); }
class Derived extends Base { extra = 1; }
class Apart { part: Dev | null = new Dev(6); }

function resetBase(b: Base) { b.part = new Dev(50); }

function viaBase(d: Derived, a: Apart): int {
    const mine = a.part!;
    resetBase(d);
    return mine.handle + d.part!.handle;
}

// a `let` that borrows a global's field, read after a call that gives a field of a class apart a new value, then
// given a fresh value itself (own_err_split_let_counted_after_call, with the call's object of another class)
class V { x: number; a: number[]; constructor(x: number) { this.x = x; this.a = [x]; } }
class N { v: V; constructor(v: V) { this.v = v; } }
class H { n: N = new N(new V(0)); }
@noinline function mk(i: number): N { return new N(new V(i)); }
function churn() { const hold: N[] = []; for (let i = 0; i < 64; i++) { hold.push(new N(new V(777))); } }
class K { n: N = mk(1); resetN(i: number): void { this.n = mk(i); churn(); } }
const HG = new H();
const k6 = new K();

function splitLet(): number {
    let sum = 0;
    for (let i = 0; i < 20; i++) {
        let n8: N = HG.n;
        k6.resetN(i + 3);
        sum += n8.v.a[0];
        n8 = mk(i + 4);
        sum += n8.v.x;
    }

    return sum + HG.n.v.x + k6.n.v.x;
}

function main() {
    assert(splitLet() == 292, "a let borrowing a global's field across a call");

    const s = new Sample();
    assert(s.initialize() == 15, "a callee's own field");
    assert(s.initialize() == 15, "again, over the old values");

    const o = new Owner();
    assert(o.run() == 63, "a function's store into another class");

    assert(swapIn(new Left(), new Right()) == 43, "a store here into another class");

    assert(viaBase(new Derived(), new Apart()) == 56, "a base class's field, a class apart");

    print("done.");
}
