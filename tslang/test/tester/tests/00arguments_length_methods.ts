// TSLANG 187: `arguments.length` in a class's methods, static methods and constructors, and in generic functions, as in
// plain functions: the parameters, less one for each optional one that is undefined (USER RULING, #1199). An override
// with or without `arguments`, or with fewer parameters, works through the base class's slot.
class A {
    m(a: number, b?: number): number {
        return arguments.length;
    }

    static s(a: number, b?: number): number {
        return arguments.length;
    }

    n(a: number, b?: number): number {
        return this.m(a, undefined) * 10 + arguments.length;
    }

    k(a: number): string {
        return "A";
    }
}

class B extends A {
    m(a: number, b?: number): number {
        return 100 + arguments.length;
    }

    k(a: number, b?: string): string {
        return "B" + arguments.length;
    }
}

class C extends A {
    m(a: number): number {
        return 200 + a;
    }
}

class P {
    n: number;
    constructor(a: number, b?: number) {
        this.n = arguments.length;
    }
}

function g<T>(a: T, b?: T): number {
    return arguments.length;
}

function main() {
    const a = new A();
    assert(a.m(1) == 1 && a.m(1, undefined) == 1 && a.m(1, 2) == 2, "method");
    assert(A.s(1) == 1 && A.s(1, undefined) == 1, "static");
    assert(a.n(1) == 11, "this.m");

    const x: A = new B();
    assert(x.m(1) == 101 && x.m(1, undefined) == 101 && x.m(1, 2) == 102, "override through the base");
    assert(x.k(1) == "B1", "an override reading arguments, called through a base that does not");
    const y = new B();
    assert(y.k(1) == "B1" && y.k(1, undefined) == "B1" && y.k(1, "s") == "B2", "override");
    const z: A = new C();
    assert(z.m(5) == 205 && z.m(5, undefined) == 205, "an override with fewer parameters");

    assert(new P(1).n == 1 && new P(1, undefined).n == 1 && new P(1, 2).n == 2, "constructor");
    assert(g(1) == 1 && g(1, undefined) == 1 && g("s", "t") == 2, "generic");

    print("done.");
}
