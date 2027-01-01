// A function that returns a class's instance, or one of two, where one of an interface or a base class is wanted (#3036, #3037); an override
// with fewer parameters than the generic method it is (#3038)
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

interface Named { name(): string; }
class A implements Named { n = 4; name() { return "A" + this.n; } }
class B extends A { name() { return "B" + this.n; } }
function makeA(): A { return new A(); }
function makeB() { return new B(); }
const named: () => Named = makeA;
const base: () => A = makeB;
const orNull: () => A | null = makeB;
same("class", named().name() + base().name() + (orNull()?.name() ?? "-"), "A4B4B4");

print("done.");
