// print (and console.log) print a value as Node's console.log does, its inspect form (user ruling 2026-11-30),
// not String()'s: tuples and nested arrays were printed `{ 1, 'a' }` and `{ 1, 2,3 }`, run-time arrays `a,b`,
// an object with a method "" (or a stray byte), -0 as 0. The test passes when the output is as below.
function main() {
    print("A", [1, 2], [1, [2, 3]]);
    const t: [number, string] = [1, "a"];
    print("B", t);
    const names: string[] = [];
    names.push("x");
    names.push("y");
    print("C", names);
    print("D", { a: 1, b: "s", c: [1, 2] }, {});
    print("E", { a: 1, f() { return 1; } });
    print("F", -0, [-0, 1.5]);
    const held: any = [{ v: 1 }, "s"];
    print("G", held);
    print("H", [3, { a: 4 }], [1, "a"]);
    print("done.");
}
