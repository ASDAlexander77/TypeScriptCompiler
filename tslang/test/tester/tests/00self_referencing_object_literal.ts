// A variable with no type written whose initializer is an object literal with methods or accessors reading the
// variable (#1468): it is declared first with the type the literal's methods take for `this`, so a method reads
// it as it reads `this`. It was "can't resolve name: counter", in a function and at the top level of a module.

const top = { n: 0, inc() { top.n++; return top.n; } };

const selfTop = {
    prop: 42,
    get self() {
        return selfTop;
    },
} satisfies { prop: number; self: any };

// ...and a literal with no methods of its own, holding one whose accessors read the variable (#1475): the tuple of
// its fields, the inner literal's field being that literal's type
const nestedTop = {
    b: {
        get foo(): string { return nestedTop.foo; },
        set foo(value: string) { nestedTop.foo = value; }
    },
    foo: ''
};

function nested() {
    const a = {
        b: {
            get foo(): string { return a.foo; },
            set foo(value: string) { a.foo = value; }
        },
        foo: '',
        n: 1,
        deeper: { c: { get twice() { return a.n * 2; } } },
    };
    a.b.foo = "x";
    a.n = 4;
    return a.b.foo + a.foo + a.n + a.deeper.c.twice;
}

interface HasN {
    n: number;
}

function readN(h: HasN) {
    return h.n;
}

function calls() {
    const c = {
        n: 1,
        twice() { return c.once() * 2; },
        once() { c.n++; return c.n; },
    };
    return c.twice() + readN(c);
}

function rebound() {
    let r = { v: 1, get() { return r.v; } };
    const first = r.get();
    r = { v: 5, get() { return r.v + 100; } };
    return first + r.get();
}

function selfChain() {
    const a = { prop: 42, get self() { return a; } };
    return a.self.self.self.prop;
}

function accessorPair() {
    const a = { _v: 0, get v(): number { return a._v; }, set v(x: number) { a._v = x * 2; } };
    a.v = 5;
    return a.v;
}

function main() {
    top.inc();
    assert(top.inc() == 2, "top");
    assert(selfTop.self.self.prop == 42, "selfTop");
    assert(calls() == 6, "calls");
    assert(rebound() == 106, "rebound");
    assert(selfChain() == 42, "selfChain");
    assert(accessorPair() == 10, "accessorPair");
    nestedTop.b.foo = "t";
    assert(nestedTop.foo == "t", "nestedTop");
    assert(nested() == "xx48", "nested");

    // in a loop: each iteration's literal reads its own variable
    let total = 0;
    for (let i = 0; i < 4; i++) {
        const o = { base: i, plus(k: number) { return o.base + k; } };
        total += o.plus(1);
    }
    assert(total == 10, "loop");

    print("done.");
}
