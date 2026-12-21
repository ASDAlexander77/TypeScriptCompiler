// A parameter property's default that calls a method of an array (#2015): the constructor's fields still to be set were
// set in the generic method's body as well - `this.rows = rows` with `this` the array, "Can't resolve property 'rows' of
// type number[]" - as a generic class's were (#1756).
class Mat {
    constructor(public rows: number, public cols: number, public d: number[] = new Array(rows * cols).fill(0)) {}
}

class Row {
    constructor(public n: number, public cells: number[] = [1, 2, 3].fill(n)) {}
}

class Grid {
    d: number[];
    constructor(public size: number, d: number[] = new Array(size).fill(7)) {
        this.d = d;
    }
}

function main() {
    const m = new Mat(2, 3);
    assert(m.rows == 2 && m.cols == 3 && m.d.length == 6 && m.d[5] == 0, "new Array(n).fill(0)");
    const r = new Row(4);
    assert(r.n == 4 && r.cells.join(",") == "4,4,4", "an array literal's fill");
    const g = new Grid(2);
    assert(g.size == 2 && g.d.length == 2 && g.d[1] == 7, "a parameter that is not a property");
    print("done.");
}
