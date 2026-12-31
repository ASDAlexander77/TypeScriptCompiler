// #2088: a union local is narrowed to what it is declared with, as an assignment narrows it, until it is given another
// value

function declared() {
    let w: number | string = 1;
    w += 1;
    assert(w == 2, "+=");
    let u: number | string = 1;
    u++;
    assert(u == 2, "++");
    u++;
    ++u;
    u -= 1;
    u *= 5;
    assert(u == 15, "one after another");
    w += "s";
    assert(w.length == 2, "a string now");
    let v: number | string = "abc";
    assert(v.length == 3, "a string's length");
    v = 5;
    assert(v + 1 == 6, "a number since");
    const c: number | string = "hello";
    assert(c.length == 5, "a const");
    let neg: number | string = -2.5;
    assert(neg * 2 == -5, "a negative number");
    const text = "named";
    let named: number | string = text;
    assert(named.length == 5, "a name's value");
}

function written(c: boolean) {
    let x: number | string = 1;
    if (c) {
        x = "s";
    }
    assert(typeof x == (c ? "string" : "number"), "after an if");

    let n: number | string = 0;
    for (let i = 0; i < 2; i++) {
        n = n + "x";
    }
    assert(n == "0xx", "after a loop");

    let q: number | string = 1;
    const g = () => { q = "g"; };
    g();
    assert(q == "g", "after a closure");
}

function readBack() {
    // read by a closure, assigned more than once before it
    let q: number | string = "s";
    q = 1;
    const g = () => q;
    q = "late";
    assert(g() == "late", "a closure reads it late");
    let r: number | string;
    r = "s";
    r = 1;
    const h = () => r;
    r = "late";
    assert(h() == "late", "a closure reads one with no initializer");
}

function nullish(c: boolean) {
    let x: number | string = 1;
    const z: number | null = c ? null : 1;
    z ?? (x = "nn");
    assert(typeof x == (c ? "string" : "number"), "after ??");
}

function main() {
    declared();
    written(true);
    written(false);
    readBack();
    nullish(true);
    nullish(false);
    print("done.");
}
