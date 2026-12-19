// `v instanceof c` with the class in an `any` asks the object about the class it holds: it was true of every
// object, the types compared being `any` and `any` (#1894). Anything else in the `any` is no class.
class A {}

class B extends A {}

class C {}

function isA(v: any, c: any): boolean {
    return v instanceof c;
}

function main() {
    assert(!isA(new B(), C), "B is no C");
    assert(isA(new C(), C), "C");

    assert(isA(new B(), A) && isA(new B(), B), "B");
    assert(!isA(new A(), B) && !isA(new C(), A), "not B, not A");
    assert(!isA(1, A) && !isA("s", A) && !isA(null, A) && !isA(undefined, A), "primitives");

    const k: any = A;
    const b = new B();
    assert(b instanceof k, "a typed object");
    assert(!(new A() instanceof (<any>B)), "an assertion");

    // a function in the `any` is no class here
    const notClass: any = (x: number) => x;
    assert(!isA(b, notClass), "a function");

    print("done.");
}
