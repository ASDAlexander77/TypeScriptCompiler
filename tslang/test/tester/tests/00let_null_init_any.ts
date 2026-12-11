// `let x = null` / `let x = undefined` is an `any`, as in TypeScript: a later `x = 5` holds a number (#1197)
let g = null;

function main() {
    let x = null;
    assert(x === null, "starts as null");
    x = 5;
    assert(x == 5, "then a number");
    x = "s";
    assert(x == "s", "then a string");
    print(x);

    let u = undefined;
    assert(u === undefined, "starts as undefined");
    u = 7;
    assert(u == 7, "then a number");

    var v = null;
    v = 3;
    assert(v == 3, "a var too");

    let n = null;
    print(n);

    g = 9;
    assert(g == 9, "a module-level let");

    printsNull();
    hoisted();
    print("done.");
}

// a value that can only be null prints as null
function printsNull() {
    const c = null;
    print(c);
    print(null);
}

// declared ahead of where they are: a `let` a closure reads before it, a `var` in a block
function hoisted() {
    const f = () => x;
    let x = null;
    x = 5;
    assert(f() == 5, "a let read before it");

    if (true) {
        var v = undefined;
    }
    v = 3;
    assert(v == 3, "a var in a block");
}
