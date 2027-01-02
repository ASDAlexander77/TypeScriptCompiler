// An object literal's method in a field whose type is a function (`inc: () => void`) is held there bound to the object itself: the
// literal was copied into the type, and its method counted in the first object (#3112). One that some objects of a list lack (#3088)
type Counter = { n: number; inc: () => void; get: () => number; tag?: () => string };

function make(n: number): Counter {
    return { n, inc() { this.n++; }, get() { return this.n; }, tag() { return "t" + this.n; } };
}

function counters() {
    const c: Counter = { n: 1, inc() { this.n++; }, get() { return this.n; } };
    c.inc();
    c.inc();
    assert(c.n == 3, "n after inc");
    c.n = 10;
    assert(c.get() == 10, "get sees what is written");
    const d = make(5);
    d.inc();
    assert(d.n == 6 && d.get() == 6 && d.tag!() == "t6", "made by a function");
    const same = d;
    same.inc();
    assert(d.n == 7, "the same object");
}

// the function is another afterwards: what is bound to the object itself is not given back with it
function writtenOver(i: number) {
    let total = 0;
    const c = make(i);
    c.inc = () => { total += 100; };
    c.inc();
    c.get = make(3).get;
    c.tag = undefined;
    assert(total == 100 && c.n == i && c.tag === undefined, "written over");
    let held: { c: Counter | null } = { c: make(i) };
    held.c = make(9);
    assert(held.c.get() == 9, "another object");
    held.c = null;
}

// a method that returns a value, for a function that returns none
function resultsNotAsked() {
    type T = { n: number; xs: number[]; h: () => void; add: (k: number) => void; g(): void };
    const t: T = {
        n: 1, xs: [], h() { return ++this.n; }, add(k) { return this.xs.push(k); },
        g() { if (this.n > 5) return this.n; this.n++; return "x" + this.n; }
    };
    t.h();
    t.add(4);
    t.g();
    assert(t.n == 3 && t.xs.length == 1, "results not asked for");
}

// fewer parameters than the field's function has
function fewerParameters() {
    type T = { n: number; f: (a: number, b: string, c?: number) => number; on?: (e: string, h: (x: number) => void) => void };
    const t: T = { n: 1, f(a) { return this.n + a; }, on(e) { this.n += e.length; } };
    t.n = 7.5;
    assert(t.f(1, "x") == 8.5 && t.f(1, "x", 2) == 8.5, "fewer parameters");
    t.on?.("abc", (x) => {});
    assert(t.n == 10.5, "an optional one");
}

function someLackIt() {
    const xs = [{ a: 1 }, { a: 2, b: "x", m() { return this.b + this.a; } }, { a: 3, b: "z" }];
    let text = "";
    for (const x of xs) text += x.a + (x.b ?? "-") + (x.m ? x.m() : "-");
    assert(text == "1--2xx23z-", "some lack it");
    xs[1].a = 9;
    assert(xs[1].m!() == "x9", "the object itself");

    const ops = [{ name: "add", run(a: number, b: number) { return a + b; } }, { name: "none" }];
    assert(ops[0].run!(5, 3) == 8 && !ops[1].run, "a method that says no this");

    const ys = [{ a: 1 }, { a: 2, b: 2, c: true }, { a: 3, b: 2.5 }];
    assert(ys[1].c === true && ys[2].c === undefined && ys[0].b === undefined && ys[2].b == 2.5, "fields some lack");
}

const ks = [{ a: 1, m(k: number) { return k + 1; } }, { a: 2 }];
for (const x of ks) assert(x.a == (x.m ? 1 : 2), "at the top of the file");

counters();
for (let i = 0; i < 100; i++) writtenOver(i);
resultsNotAsked();
fewerParameters();
someLackIt();
print("done.");
