// Properties a function held in a local const is given after it: each a `let` of the block, which the function
// captures - each function made has its own (#1937). It was "can't resolve name: f".
function make() {
    const f = () => ++f.count;
    f.count = 10;
    return f;
}

function main() {
    const f = () => ++f.count;
    f.count = 0;
    f();
    f();
    assert(f.count == 2, "count");

    const greet = function (n: string) {
        return greet.prefix + n;
    };
    greet.prefix = "hi ";
    assert(greet("a") == "hi a", "prefix");
    greet.prefix = "yo ";
    assert(greet("b") == "yo b" && greet.prefix == "yo ", "prefix set again");

    const a = make();
    const b = make();
    a();
    a();
    b();
    assert(a() == 13 && b() == 12, "each its own");

    print("done.");
}
