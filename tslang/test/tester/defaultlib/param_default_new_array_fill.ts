// A parameter's default `new Array(n).fill(v)` kept as a field (#2028): under -mm=own the value is the new array, the
// call's own, not fill's result, a borrow of it ("'this value' is a parameter, kept here")
class Mat {
    constructor(public rows: number, public cols: number, public d: number[] = new Array(rows * cols).fill(0)) {}
}

class Grid {
    d: number[];
    constructor(public size: number, d: number[] = new Array(size).fill(7)) {
        this.d = d;
    }
}

function filled(n: number) { return new Array(n).fill("x"); }

function main() {
    const m = new Mat(2, 3);
    assert(m.rows == 2 && m.cols == 3 && m.d.length == 6 && m.d[5] == 0, "a parameter property's default");
    const given = new Mat(1, 1, [5]);
    assert(given.d[0] == 5, "a value given");
    const g = new Grid(2);
    assert(g.size == 2 && g.d.length == 2 && g.d[1] == 7, "a parameter kept by the body");
    const l = new Array(3).fill(1);
    assert(l.length == 3 && l[2] == 1 && filled(2).join("") == "xx", "a local and a returned one");
    print("done.");
}
