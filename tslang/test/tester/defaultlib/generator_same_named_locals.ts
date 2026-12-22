// Locals of one name in a generator: one hiding a parameter (#2110), and two of different types in blocks or loops beside
// each other, which shared one field of its state (garbage, or a crash)
function* hides(k: number): Generator<string> {
    let x: number | string = "init";
    x = k;
    yield "" + x;
    {
        const k = "local";
        x = k;
    }
    yield "" + x;
    yield "" + k;
}

function* blocks(): Generator<string> {
    { const x = "s"; yield x; }
    { const x = 5; yield "" + x; }
    { let x = 2.5; yield "" + x; }
    { const x = "t"; yield x; }
}

function* loops(): Generator<string> {
    for (const q of ["a", "b"]) yield q;
    for (const q of [1, 2]) yield "" + q;
    for (const q of [1.5]) yield "" + q;
}

function all(g: Generator<string>) {
    let s = "";
    for (const v of g) s += v + ";";
    return s;
}

function main() {
    assert(all(hides(1)) == "1;local;1;", "a local hiding a parameter");
    assert(all(blocks()) == "s;5;2.5;t;", "blocks beside each other");
    assert(all(loops()) == "a;b;1;2;1.5;", "loops beside each other");
    print("done.");
}

main();
