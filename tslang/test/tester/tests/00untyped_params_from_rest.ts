// An untyped parameter of a function given for one with a rest parameter (`function (x, y)` for
// `(...args: A) => void`) is an element of it, not the whole rest parameter (GitHub #1198,
// tsc's contextualParamTypeVsNestedReturnTypeInference1.ts).
let out = "";

function spread<A extends any[]>(f: (...args: A) => void, ...a: A) {
    f(...a);
}

function sum(f: (...args: number[]) => void) {
    f(1, 2);
}

function pair(f: (...args: [number, string]) => void) {
    f(3, "c");
}

function main() {
    spread(function (x, y) { out += `${x}${y}`; }, 1, "b");
    sum((p, q) => { out += `${p + q}`; });
    pair((n, s) => { out += `${n}${s}`; });
    assert(out == "1b33c", "each parameter is an element of the rest parameter");
    print("done.");
}
