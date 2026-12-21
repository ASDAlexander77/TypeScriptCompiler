// An array literal's method that gives back its receiver (#2034): `[1, 2, 3].fill(n)`, `.sort()`, `.reverse()` - under
// -mm=own the call's value was a borrow of the literal made for it, and keeping it (a parameter property's default, a
// field, a return) was "'this value' is a parameter, kept here"; the array literal is now the value
class Row {
    constructor(public n: number, public cells: number[] = [1, 2, 3].fill(n)) {}
}

class Sorted {
    constructor(public v: number[] = [3, 1, 2].sort()) {}
}

class Names {
    list: string[] = ["b", "c", "a"].sort();
}

function filled(n: number) {
    return [0, 0, 0, 0].fill(n, 1, 3);
}

function main() {
    assert(new Row(4).cells.join(",") == "4,4,4", "fill as a parameter property's default");
    assert(new Row(1, [9]).cells.join(",") == "9", "the default not used");
    assert(new Sorted().v.join(",") == "1,2,3", "sort as a default");
    assert(new Names().list.join(",") == "a,b,c", "a field's initializer");
    assert(filled(5).join(",") == "0,5,5,0", "returned");
    const r = [5, 6, 7].reverse();
    assert(r.join(",") == "7,6,5", "reverse kept in a local");
    let total = 0;
    for (let i = 0; i < 3; i++) {
        const row = new Row(i);
        total += row.cells[0] + row.cells[2];
    }
    assert(total == 6, "made in a loop");
    print("done.");
}
