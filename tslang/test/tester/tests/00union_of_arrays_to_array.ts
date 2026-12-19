// An array literal of rows mixing fractions and integers is `(number[] | s32[])[]` (USER RULING 2026-12-01). Given as
// `number[][]` each row is the member its tag names, its numbers converted (#1941: "cast from array type ... is not
// supported", with no location); and so is one `number[] | s32[]` given as `number[]`. (Not -mm=own, where the
// copy of the rows is refused.)
function rows(a: number[][]) {
    return a.length;
}

function sum(a: number[]) {
    let s = 0;
    for (const x of a) s += x;
    return s;
}

function main() {
    const b = [[0.5, 0], [0, 2]];
    assert(rows(b) == 2, "given as number[][]");
    const m: number[][] = b;
    assert(m[1][1] + m[0][0] == 2.5 && m[1][1] / 4 == 0.5, "read as numbers");

    const u = rows(b) > 5 ? [0.5] : [3, 4];
    assert(sum(u) == 7, "one union given as number[]");
    print("done.");
}
