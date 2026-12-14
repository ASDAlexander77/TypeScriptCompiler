// A class extending a local `const` of a class-value type inside a function (`const jS: typeof A = null!; class C extends
// jS`): the base expression is the const's initializer, and erasing it as an unused read of the base left the const naming
// an erased op on the next pass - a crash (tsc's extendPrivateConstructorClass2). It is the error a module const gives.
class A {}

function m() {
    const jS: typeof A = null!;
    class C extends jS {}
}

function main() {
    m();
}
