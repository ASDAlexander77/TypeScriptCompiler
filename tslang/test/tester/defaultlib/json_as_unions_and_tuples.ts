// JSON.parse given as a union of shapes (#2121) and as an array of tuples (#2122)
type Shape = { kind: "c"; r: number } | { kind: "s"; w: number; label?: string } | { kind: "n" };

function area(s: Shape) {
    if (s.kind === "c") return s.r * 10;
    if (s.kind === "s") return s.w * s.w;
    return 0;
}

function main() {
    assert(area(JSON.parse('{"kind":"s","w":3}') as Shape) == 9, "the second shape");
    assert(area(JSON.parse('{"r":2,"kind":"c"}') as Shape) == 20, "the first, its fields in another order");
    assert(area(JSON.parse('{"kind":"n"}') as Shape) == 0, "the last");

    const pairs = JSON.parse('[["a",1],["b",2.5]]') as [string, number][];
    let text = "";
    for (const [k, v] of pairs) text += k + v + ";";
    assert(pairs.length == 2 && text == "a1;b2.5;", "an array of tuples");
    const one = JSON.parse('["x", true]') as [string, boolean];
    assert(one[0] == "x" && one[1], "one tuple");
    print("done.");
}
