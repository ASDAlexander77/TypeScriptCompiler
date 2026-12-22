// for...of over a local array or a literal in a generator (#2111, refused by -mm=own), and over an array that may be
// missing (#2114)
function* text(): Generator<number> {
    let x: number | string = "init";
    yield 0;
    for (const q of [1, 2]) {
        x = "q" + q;
    }
    assert(x == "q2", "a string made in the loop");
    yield 1;
    assert(x == "q2", "kept over a yield");
}

function* squares(n: number): Generator<number> {
    const a: number[] = [];
    for (let i = 0; i < n; i++) a.push(i * i);
    for (const v of a) {
        if (v == 1) continue;
        if (v > 5) break;
        yield v;
    }
}

function* pairs(): Generator<string> {
    for (const q of ["a", "b"]) {
        for (const w of ["x", "y"]) yield q + w;
    }
}

function main() {
    let n = 0;
    for (const q of text()) n++;
    assert(n == 2, "two values");
    let s = "";
    for (const v of squares(4)) s += v + ";";
    assert(s == "0;4;", "continue and break");
    s = "";
    for (const v of pairs()) s += v + ";";
    assert(s == "ax;ay;bx;by;", "a literal in a loop over a literal");

    const g: Record<string, [string, number][]> = { a: [["b", 1], ["c", 4]] };
    s = "";
    for (const [v, w] of g["a"]) s += v + w + ";";
    assert(s == "b1;c4;", "tuples of a dictionary's array");
    print("done.");
}

main();
