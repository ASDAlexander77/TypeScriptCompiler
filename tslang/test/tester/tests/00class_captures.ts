// #2364: the members of a class declared in a function read the function's locals. Each instance holds them.
function greeter(n: string) {
    return class {
        name2 = n;
        hi() { return "hi " + n; }
    };
}

function counter(start: number) {
    class Counter {
        n = start;
        inc() { this.n += start; return this.n; }
    }

    return new Counter();
}

// made by a member of its own
function chain(prefix: string) {
    class Link {
        constructor(public v: number) {}
        label() { return prefix + this.v; }
        after() { return new Link(this.v + 1); }
    }

    return new Link(1).after().after().label();
}

function derived(tag: string) {
    class Base {
        constructor(public id: number) {}
        show() { return tag + this.id; }
    }

    const extra = tag + "!";
    class Derived extends Base {
        constructor(id: number) { super(id * 2); }
        show() { return super.show() + extra; }
    }

    class Plain extends Base {
        twice() { return this.show() + this.show(); }
    }

    assert(new Plain(3).twice() == tag + "3" + tag + "3", "inherited");
    const b: Base = new Derived(4);
    assert(b instanceof Derived, "instanceof");
    assert(!(new Base(1) instanceof Derived), "not instanceof");
    return b.show();
}

// the same name, but not that variable
function shadowed(n: number) {
    class C {
        constructor(public n: number) {}
        twice(k: number = n) { let n = k; return n * 2; }
    }

    return new C(n + 1).n + new C(1).twice();
}

// a `let` that nothing writes
function unwritten() {
    let k = 3;
    let text = "t";
    class C {
        both() { return text + k; }
    }

    return new C().both() + text;
}

function main() {
    const A = greeter("a");
    const B = greeter("b");
    assert(new A().hi() == "hi a", "a's method");
    assert(new B().name2 == "b", "b's field");
    assert(new A().name2 == "a", "a's field");

    const c = counter(2);
    c.inc();
    assert(c.inc() == 6, "inc");
    assert(counter(5).inc() == 10, "another counter");

    assert(chain("n") == "n3", "chain");
    assert(derived("x") == "x8x!", "derived");
    assert(unwritten() == "t3t", "unwritten");
    assert(shadowed(3) == 10, "shadowed");

    let sum: number = 0;
    for (let i = 0; i < 20000; i++) {
        const K = greeter("k" + i);
        sum += new K().hi().length;
    }

    assert(sum > 0, "many times");
    print("done.");
}
