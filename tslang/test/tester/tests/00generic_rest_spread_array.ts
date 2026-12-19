// An array spread into a generic rest parameter is the parameter (#1948): only its first element was passed, so
// `concat(...parts)` appended one array of three.
function joinAll<T>(first: T[], ...rest: T[][]): T[] {
    const out: T[] = [];
    for (const v of first) out.push(v);
    for (const r of rest) {
        for (const v of r) out.push(v);
    }

    return out;
}

function main() {
    const parts = [[1], [2], [3]];
    const a = joinAll([0], ...parts);
    assert(a.length == 4 && a[3] == 3, "s32 parts");

    // the parts converted to the parameter's type
    const b = joinAll([0.5], ...parts);
    assert(b.length == 4 && b[0] == 0.5 && b[2] == 2, "number first, s32 parts");

    const c = [4, 5];
    const d = joinAll([0], ...[[3], c]);
    assert(d.length == 4 && d[3] == 5, "array literal spread");

    print("done.");
}
