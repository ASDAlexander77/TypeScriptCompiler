import { Nested, makeList, sumOf, makeNested, depthOf, makePair, countOf, ListBox, Inner } from './export_recursive_aliases'

function main() {
    assert(sumOf(makeList()) == 6, "an alias not exported");
    assert(sumOf([1, [2, [3, 4]]]) == 10, "...a value of it made here");
    assert(depthOf(makeNested()) == 3, "an alias that is an array of itself");
    const nested: Nested = [1, [2]];
    assert(depthOf(nested) == 2, "...a value of it made here");
    assert(countOf(makePair()) == 3, "an alias in its tuple");
    assert(new ListBox([1, [2]]).sum() == 3, "a class's field");
    assert(Inner.rowsOf(Inner.makeRows()) == 2, "in a namespace, not exported");
    const cells: Inner.Cells = [1, 2, [3]];
    assert(Inner.cellsOf(cells) == 3, "in a namespace");
    print("done.");
}
