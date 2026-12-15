// GitHub #1443: `arguments` given straight to a generic library call (`Array.from(arguments)`): the local it is held in
// was also made while the call's argument was evaluated for its type, and the scope released that one too, a slot of
// the scratch module ("null operand found"). With or without a rest parameter.
function f(...r: number[]) {
    return Array.from(arguments);
}

function g(x: number, y: number) {
    return Array.from(arguments).length;
}

function k(x: number, ...r: number[]) {
    const a = Array.from(arguments);
    return a.length;
}

function c(x: number, y: number) {
    return [].concat(arguments).length;
}

function d(x: number, y: number) {
    Array.from(arguments);
    return 1;
}

// (tsc's modularizeLibrary_UsingES5LibAndES6ArrayLib: untyped parameters)
function u(x, y, z) {
    return Array.from(arguments);
}

function main() {
    assert(f(1, 2).length == 2, "a rest parameter");
    assert(f().length == 0, "no arguments");
    assert(g(1, 2) == 2, "two parameters");
    assert(k(1, 2, 3) == 3, "a parameter and a rest one");
    assert(c(1, 2) == 2, "concat");
    assert(d(1, 2) == 1, "the result discarded");
    assert(u(1, 2, 3).length == 3, "untyped parameters");
    print("done.");
}
