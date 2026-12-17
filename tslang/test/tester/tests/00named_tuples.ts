// A tuple whose elements have names: they are read by name and by position, and it is an array of them (#1650)
type Point = [x: number, y: number];
type Entry = [key: string, count: number];
type Shape = [kind: "dot", at: number] | [kind: "line", from: number, to: number];

function sum(p: Point) {
    let r = 0;
    for (const v of p) r += v;
    return r;
}

function show(e: Entry) {
    let s = "";
    for (const v of e) s += v + ";";
    return s;
}

function count(s: Shape) {
    let n = 0;
    for (const v of s) n++;
    assert(n == s.length);
    return n;
}

function main() {
    const p: Point = [3, 4];
    assert(p.length == 2 && p.x == 3 && p[1] == 4 && sum(p) == 7);
    for (let i = 0; i < p.length; i++) assert(p[i] == 3 + i);

    const [a, b] = p;
    assert(a == 3 && b == 4);
    const all = [...p, 5];
    assert(all.length == 3 && all[0] == 3 && all[2] == 5);

    const e: Entry = ["k" + p.length, 2];
    assert(e.length == 2 && e.key == "k2" && e.count == 2 && show(e) == "k2;2;");
    const [key, n] = e;
    assert(key == "k2" && n == 2);

    assert(count(["dot", 1]) == 2 && count(["line", 1, 2]) == 3);

    // in an array, written by name
    const ps: Point[] = [[1, 2], [3, 4]];
    ps[1].x = 10;
    let total = 0;
    for (const q of ps) total += sum(q);
    assert(total == 17 && ps[0].length == 2);
    for (const [x, y] of ps) total += x * y;
    assert(total == 59);

    // an object is no array
    const o = { x: 1, y: "a" };
    assert(o.x == 1 && o.y == "a");
    print("done.");
}

main();
