// An array literal of arrays with different element types is an array of their union (USER RULING 2026-12-01):
// `[[...t], [3]]` is a `(number[] | s32[])[]`, not the tuple `[number[], s32[]]`, and `[[1, 2], ["x"]]` a
// `(s32[] | string[])[]`. An element read out of one of them is the element of the array it holds, told by its tag.
function sum(i: number) {
    const t = [1, i];
    const a = [[...t], [3]];
    let s = 0;
    for (const x of a) {
        s += x.length;
    }

    return s + a[0][1] + a[1][0];
}

function main() {
    for (let i = 0; i < 3; i++) {
        assert(sum(i) == 3 + i + 3, "spread and constant");
        const b = [[1.5], [3]];
        assert(b.length == 2 && b[0][0] == 1.5 && b[1][0] == 3, "number[] and s32[]");
        const d = [[1, 2], ["x" + i]];
        assert(d.length == 2 && d[0][1] == 2 && d[1][0] == "x" + i, "s32[] and string[]");
    }

    print("done.");
}
