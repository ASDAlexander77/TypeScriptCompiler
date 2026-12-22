// A loop left while it yields closes what it iterates (#2106): the inner finally runs
let log = "";

function* src(): Generator<number> {
    try {
        yield 1;
        yield 2;
    } finally {
        log += "closed;";
    }
}

function* twice(): Generator<number> {
    for (const x of src()) yield x * 2;
}

// (the body of the loop is the `return` itself, with no block around it)
function first(it: Iterable<number>) {
    for (const x of it) return x;
    return 0;
}

function main() {
    for (const v of twice()) {
        log += v + ";";
        break;
    }
    assert(log == "2;closed;", "break");

    log = "";
    const t = twice();
    t.next();
    t.return!(0);
    assert(log == "closed;", "return()");

    log = "";
    for (const v of twice()) log += v + ";";
    assert(log == "2;4;closed;", "run to its end closes once");

    log = "";
    assert(first([5, 6]) == 5, "an array as an Iterable");
    const g = src();
    for (const v of g) break;
    assert(log == "closed;", "a break alone as the body");
    print("done.");
}

main();
