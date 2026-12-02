// An array literal of a runtime array and an all-literal one: `["c", "d"]` beside `["a" + i, "b"]` is a constant
// array, which widens to the string[] the other is. It was stored as the constant's data, not as an array, and
// reading it read past the constant. And `[["a", 301349860000], ["c", 0]]`, an array of (string | s64)[] and
// (string | s32)[], taken apart: -mm=own refused the cast of the narrower element.
function main() {
    for (let i = 0; i < 3; i++) {
        const data = [["a" + i, "b"], ["c", "d"]];
        let s = "";
        for (const [k, v] of data) s += k + v + ",";
        for (const row of data) s += row.length + ",";
        const [x, y] = data[1];
        s += x + y;
        print(s);
        assert(s == "a" + i + "b,cd,2,2,cd");
    }

    const mixed = [["a" + 1, 301349860000], ["c", 7]];
    let t = "";
    for (const [k, v] of mixed) t += k + ":" + v + ",";
    print(t);
    assert(t == "a1:301349860000,c:7,");

    print("done.");
}
