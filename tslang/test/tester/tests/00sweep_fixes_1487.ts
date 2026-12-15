// Found by the tsc compiler-tests sweep of 2026-12-15 (#1487 - #1490).

// #1487: a field's initializer is written in the class's body, where the constructor's parameters are not seen
const x = 1;
class C {
    p = x;
    constructor(x: string) { }
}

class D {
    p = x;
    q: number;
    constructor(x: number) { this.q = x; }
}

// ...a parameter property is still the parameter
class E {
    w = this.x * 2;
    constructor(public x: number) { }
}

// #1489: `return undefined` in a function declared to return nothing
let called = 0;
function nothing(): void {
    called++;
    return undefined;
}

function nothingEarly(flag: boolean): void {
    if (flag) return undefined;
    called += 10;
}

// #1490: a const holding the result of a call that returns nothing, or never returns
function noValue() { called += 100; }

function main() {
    const c = new C("s");
    assert(c.p == 1, "C.p is the outer x");
    const d = new D(42);
    assert(d.p == 1, "D.p is the outer x");
    assert(d.q == 42, "D.q is the parameter");
    const e = new E(3);
    assert(e.x == 3 && e.w == 6, "E's parameter property");

    nothing();
    nothingEarly(true);
    nothingEarly(false);
    assert(called == 11, "void functions returning undefined");

    // #1488: `&&` and `||` giving an array literal
    let n = 123;
    const a1 = (n && [1]) || n;
    print(a1);
    const a2 = n && [1] || [2];
    print(a2);
    let z = 0;
    const a3 = z || [3];
    print(a3);

    const v = noValue();
    assert(v === undefined, "a call that returns nothing gives undefined");
    assert(called == 111, "noValue ran");

    const thrower = () => { throw "thrown"; };
    let caught = 0;
    try {
        const t = thrower();
        print(t);
    } catch (err) {
        caught++;
    }

    try {
        for (const k in thrower()) {
            print(k);
        }
    } catch (err) {
        caught++;
    }

    for (const k in noValue()) {
        print(k);
    }

    assert(caught == 2, "both throws caught");
    assert(called == 211, "noValue ran again");

    print("done.");
}
