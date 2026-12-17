// structuredClone, by the type of the value (#1718)

type Tree = { v: number; kids: Tree[] };

function main() {
    const a = { a: [1, 2], b: { c: "d" } };
    const c = structuredClone(a);
    c.a.push(3);
    c.b.c = "e";
    assert(c.a.length == 3 && a.a.length == 2, "an array in an object");
    assert(c.b.c == "e" && a.b.c == "d", "an object in an object");

    const rows = [{ n: 1 }, { n: 2 }];
    const copied = structuredClone(rows);
    copied[0].n = 5;
    assert(rows[0].n == 1 && copied[0].n == 5 && copied[1].n == 2, "an array of objects");

    const tree: Tree = { v: 1, kids: [{ v: 2, kids: [] }, { v: 3, kids: [{ v: 4, kids: [] }] }] };
    const tree2 = structuredClone(tree);
    tree2.kids[1].kids[0].v = 40;
    assert(tree.kids[1].kids[0].v == 4 && tree2.kids[1].kids[0].v == 40, "a type of itself");

    assert(structuredClone(5) == 5 && structuredClone("s") == "s", "plain values");
}

main();
print("done.");
