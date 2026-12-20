// An array pattern's default is taken for an element read as an `any` that is undefined - past the end, or holding
// undefined: of `any[]`, and of `any[] | string[]` (an untyped `[]` beside a typed array, `{ tags: [] }`) (#1982).
// (joined here: the test runs without the default library, which has `join`)
function joined<I>(xs: I, sep = ",") {
    let r = "";
    let first = true;
    for (const x of xs) {
        r += (first ? "" : sep) + x;
        first = false;
    }
    return r;
}

function main() {
    const data = [{ id: 1, tags: ["x", "y"] }, { id: 2, tags: [] }];
    const firsts: string[] = [];
    for (const { tags: [first = "none"] } of data) firsts.push(first);
    assert(joined(firsts) == "x,none", "in a loop over objects");
    const [f = "d"] = data[1].tags;
    assert(f == "d", "of the union of arrays");

    const xs: any[] = [undefined, 2];
    const [a = "da", b = "db", c = "dc"] = xs;
    assert(a == "da" && b == 2 && c == "dc", "of any[]: undefined, a value, past the end");
    print("done.");
}
