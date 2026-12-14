// An array literal indexed straight as a call argument (`first([[k1]][0])`, #1385): the parameter's type is the
// element's, not the literal's - it was pushed down to `[[k1]]`, typed `K[]`: "cast from class to array type is not
// supported". Nor the index's.
class K { x: number = 2; }
function first(ks: K[]): number { return ks[0].x; }
function sum(ns: number[]): number { let s = 0; for (const n of ns) s += n; return s; }
function main() {
    const k1 = new K();
    assert(first([[k1]][0]) == 2, "literal of arrays indexed as an argument");
    const a = [[k1]];
    assert(first(a[0]) == 2, "a local of arrays indexed as an argument");
    assert(sum([[1, 2], [3, 4]][1]) == 7, "numbers");
    assert(first([[k1], [new K()]][[0, 1][1]]) == 2, "a literal index");
    print("done.");
}
