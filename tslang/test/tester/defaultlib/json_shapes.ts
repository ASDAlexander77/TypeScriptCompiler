// #1569: JSON.stringify of objects of different shapes in one array
function main() {
    assert(JSON.stringify([{ a: 1 }, { b: "x" }]) == '[{"a":1},{"b":"x"}]', "two shapes");
    assert(JSON.stringify([1, { a: 1 }, { b: "x", c: [1, 2] }, null, "s"]) == '[1,{"a":1},{"b":"x","c":[1,2]},null,"s"]', "and values");
    assert(JSON.stringify({ items: [{ k: 1 }, { m: [{ p: true }, { q: 2 }] }] }) == '{"items":[{"k":1},{"m":[{"p":true},{"q":2}]}]}', "inside");
    print("done.");
}
